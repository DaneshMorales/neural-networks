"""Bees Algorithm in Torch: local search, scouting, abandonment, and history."""
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

import torch

from .optimizer import Optimizer


@dataclass(frozen=True)
class _Site:
    """One retained search center; radius is an absolute per-coordinate half-width.

    An improved center keeps its ID and radius, and resets failures to zero.
    Abandonment creates a new ID. Never mutate a retained position tensor in place.
    """

    id: int
    position: torch.Tensor
    value: float | None
    radius: float
    failures: int = 0


class BeeOptimizer(Optimizer):
    """Maximize objective(model) with independent local searches and global scouts.

    Flat optimConfig fields, with defaults:
        optimizerType: 'Bee'               # Required, case-sensitive.
        n_sites: int = 5                   # Retained search centers; > 0.
        n_elite_sites: int = 1             # Best sites getting elite recruits; 0..n_sites.
        n_foragers_site: int = 10          # Trials per nonelite site; > 0.
        n_foragers_elite: int = 15         # Trials per elite site; > 0.
        n_scouts: int = 10                 # Additional global candidates per step; >= 0.
        stagnation_limit: int = 10         # Failed local searches before restart; >= 0.
        shrink_factor: float = 0.2         # Fraction of radius removed on failure; [0,1].
        initial_ngh: float = 1.0           # Initial fraction of bound width; [0,1].
        min_param_value: float = -10       # Inclusive lower bound on every parameter.
        max_param_value: float = 10        # Inclusive upper bound; > lower bound.
        init_spread: float | None = None   # Initial-site half-width around model; >= 0.
        seed: int | None = None            # Private Torch RNG; 0 <= seed < 2**64.

    initialRadius = initial_ngh * (max_param_value - min_param_value) / 2.
    A local trial perturbs EVERY flattened coordinate independently within
    +/- radius, then clips to bounds. init_spread affects initial sites only;
    it does not restrict later scouts, restarts, or local neighborhoods.

    Public population properties return independent tensors: positions [S,D] on
    the model device; siteValues [S] CPU float64 (None until scored); siteIds,
    neighborhoodRadii, stagnationCounts [S] on CPU. Scored sites are ranked by
    descending CI; row indices are ranks, while siteIds track their identity.
    parameterInfo maps ALL selected weights and biases to flat [start, stop) ranges.

    bestPosition/bestValue/bestModel retain an independent historical incumbent.
    currentValue/currentP describe the best current site and its objective context.
    initialState, history, refreshHistory hold detached CPU snapshots; see
    _make_record(). totalEvaluations counts calls in successfully committed events.
    The objective must be deterministic/read-only; it owns channel/Kraus generation
    and train/eval mode. No backward or NumPy conversion occurs. Live parameter
    identities, requires_grad flags, and existing .grad values are preserved.
    """

    DEFAULTS = dict(n_sites=5, n_elite_sites=1, n_foragers_site=10,
                    n_foragers_elite=15, n_scouts=10, stagnation_limit=10,
                    shrink_factor=0.2, initial_ngh=1.0,
                    min_param_value=-10.0, max_param_value=10.0,
                    init_spread=None, seed=None)

    def __init__(self, model, optimConfig, *, objective=None,
                 continuationPolicy=None, graphingPolicy=None):
        """Validate settings and initialize sites WITHOUT evaluating the objective.

        Site 0 is the exact supplied model. Others are uniform in the bounds, or
        their intersection with model +/- init_spread. Initial sites are unranked.
        Require getParams()/setParams(flat_position) and nonempty, unique, finite,
        real floating leaf tensors sharing a CPU/CUDA dtype/device. Bounds must
        contain the starting parameters and fit that dtype with finite width.
        seed=None selects a fresh seed, exposed as self.seed, without using the
        global Torch RNG. Wrong types raise TypeError; bad values raise ValueError.
        """
        config = self._validate_config(optimConfig)
        if objective is not None and not callable(objective):
            raise TypeError('objective must be callable or None.')
        if not callable(getattr(model, 'getParams', None)) or not callable(getattr(model, 'setParams', None)):
            raise TypeError('Bee requires model.getParams() and model.setParams(position).')
        self.parameters = list(model.getParams())
        self._validate_parameters(self.parameters)
        self.dtype, self.device = self.parameters[0].dtype, self.parameters[0].device
        self.parameterInfo = self._parameter_layout(model, self.parameters)
        self.numParameters = self.parameterInfo[-1]['stop']
        self._lower, self._upper = config['min_param_value'], config['max_param_value']
        width = self._upper - self._lower
        limits = torch.tensor([self._lower, self._upper, width], dtype=self.dtype)
        if not torch.isfinite(limits).all() or not limits[0] < limits[1]:
            raise ValueError('Bee bounds must be distinct with finite width in the parameter dtype.')
        initial = self._pack_parameters()
        if ((initial < self._lower) | (initial > self._upper)).any():
            raise ValueError('Bee bounds must include the starting model parameters.')
        super().__init__(model, config, objective=objective,
                         continuationPolicy=continuationPolicy, graphingPolicy=graphingPolicy)
        self._generator = torch.Generator(device=self.device)
        self.seed = self._generator.seed() if config['seed'] is None else config['seed']
        self._generator.manual_seed(self.seed)
        self.initialRadius = config['initial_ngh'] * (width / 2)
        spread = width if config['init_spread'] is None else min(config['init_spread'], width)
        lower, upper = (initial - spread).clamp_min(self._lower), (initial + spread).clamp_max(self._upper)
        positions = lower + self._random((config['n_sites'], self.numParameters)) * (upper - lower)
        positions.clamp_(self._lower, self._upper)
        positions[0].copy_(initial)
        self._sites = [_Site(i, position.clone(), None, self.initialRadius)
                       for i, position in enumerate(positions)]
        self._nextSiteId = config['n_sites']
        self.bestPosition, self.bestValue = initial.clone(), None
        self.currentValue = self.currentP = None
        self.objectiveVersion = self.totalEvaluations = 0
        self.initialState = None
        self.refreshHistory = []

    @property
    def positions(self):
        """Copy current site positions [S,D]; ranked only after first scoring."""
        return torch.stack([site.position for site in self._sites])

    @property
    def siteValues(self):
        """Copy current site scores [S] on CPU, or None before first scoring."""
        return None if self._sites[0].value is None else torch.tensor(
            [site.value for site in self._sites], dtype=torch.float64, device='cpu')

    @property
    def siteIds(self):
        """Copy site identities [S]; replacements get new IDs, ranks may change."""
        return torch.tensor([site.id for site in self._sites], dtype=torch.int64, device='cpu')

    @property
    def neighborhoodRadii(self):
        """Copy current absolute per-coordinate half-widths [S] on CPU."""
        return torch.tensor([site.radius for site in self._sites], dtype=torch.float64, device='cpu')

    @property
    def stagnationCounts(self):
        """Copy consecutive failed local-search counts [S] on CPU."""
        return torch.tensor([site.failures for site in self._sites], dtype=torch.int64, device='cpu')

    @torch.no_grad()
    def _step(self):
        """Search once, update bestModel explicitly, and append one history record.

        First score/rank all S initial sites, including the supplied model, and
        save initialState. Search the best E sites with elite recruits and the
        others with ordinary recruits. Accept strict local improvements; a tie
        shrinks the radius and increments failures. At the START of a search,
        failures >= stagnation_limit abandons that site: use its recruit budget
        for global samples and retain their best with a new ID and reset radius.
        Add n_scouts fresh global candidates and keep the best S resulting sites.

        Compare the initial/current winners with the incumbent; strict improvement
        replaces bestPosition/bestValue and an independent bestModel snapshot.
        Ties preserve the incumbent. Leave the live model at the best CURRENT site.
        Commit one record; do not increment epoch or call policies (step owns both).
        Cost per update: n_scouts + E*n_foragers_elite + (S-E)*n_foragers_site;
        first update adds S initialization calls. Restarts reuse the recruit budget.

        On failure restore live weights and private RNG. Do not publish sites,
        incumbent, initialState, history, counters, or IDs. Exceptions propagate;
        objective-side config/buffer/external mutations are outside this rollback.
        """
        self._check_parameter_references()
        original, rng_state = self._pack_parameters(), self._generator.get_state()
        p_value = self._p_snapshot()
        try:
            sites = self._sites
            best_position, best_value = self.bestPosition, self.bestValue
            initial_record, total = self.initialState, self.totalEvaluations
            if sites[0].value is None:
                values = self._evaluate_positions(self.positions)
                before_value = float(values[0])
                evaluations = self._evaluation_batch(self.positions, values, 'initial',
                                                     [site.id for site in sites], [-1] * len(sites))
                sites = sorted([replace(site, value=float(value)) for site, value in zip(sites, values)],
                               key=lambda site: -site.value)
                best_position, best_value = sites[0].position.clone(), sites[0].value
                total += len(sites)
            else:
                before_value = sites[0].value
                evaluations = None
            if initial_record is None:
                initial_record = self._make_record(self.epoch, 'initial', sites, best_position, best_value,
                                                   p_value, [evaluations] if evaluations else [], total,
                                                   objective_before=before_value)
            sites, batches, restarted, next_id = self._search_sites(sites)
            total += sum(len(batch['objectives']) for batch in batches)
            if sites[0].value > best_value:
                best_position, best_value = sites[0].position.clone(), sites[0].value
            best_model = self.bestModel
            if self.bestValue is None or best_value > self.bestValue:
                best_model = self._snapshot_at(best_position)
            record = self._make_record(self.epoch + 1, 'update', sites, best_position, best_value,
                                       p_value, batches, total, objective_before=before_value,
                                       restarted=restarted)
            self.model.setParams(sites[0].position)
        except Exception:
            self._generator.set_state(rng_state)
            self.model.setParams(original)
            raise
        self._sites, self._nextSiteId = sites, next_id
        self.bestPosition, self.bestValue, self.bestModel = best_position, best_value, best_model
        self.currentValue, self.currentP = sites[0].value, p_value
        self.initialState, self.totalEvaluations = initial_record, total
        self.history.append(record)
        return record

    def _search_sites(self, sites):
        """Return searched/ranked sites and every trial, without changing live state."""
        config = self.optimConfig
        searched, batches, restarted = [], [], []
        next_id = self._nextSiteId
        for rank, site in enumerate(sites):
            count = config['n_foragers_elite'] if rank < config['n_elite_sites'] else config['n_foragers_site']
            abandon = site.failures >= config['stagnation_limit']
            if abandon:
                positions = self._sample_global(count)
                candidate_id, kind = next_id, 'restart'
                next_id += 1
                restarted.append(site.id)
            else:
                offsets = (2 * self._random((count, self.numParameters)) - 1) * site.radius
                positions = (site.position + offsets).clamp(self._lower, self._upper)
                candidate_id, kind = site.id, 'forager'
            values = self._evaluate_positions(positions)
            batches.append(self._evaluation_batch(positions, values, kind,
                                                  [candidate_id] * count, [site.id] * count))
            winner = int(values.argmax())
            if abandon:
                searched.append(_Site(candidate_id, positions[winner].clone(), float(values[winner]),
                                      self.initialRadius))
            elif float(values[winner]) > site.value:
                searched.append(replace(site, position=positions[winner].clone(),
                                        value=float(values[winner]), failures=0))
            else:
                searched.append(replace(site, radius=site.radius * (1 - config['shrink_factor']),
                                        failures=site.failures + 1))
        count = config['n_scouts']
        if count:
            positions = self._sample_global(count)
            values = self._evaluate_positions(positions)
            ids = list(range(next_id, next_id + count))
            batches.append(self._evaluation_batch(positions, values, 'scout', ids, [-1] * count))
            searched.extend(_Site(i, position.clone(), float(value), self.initialRadius)
                            for i, position, value in zip(ids, positions, values))
            next_id += count
        return sorted(searched, key=lambda site: -site.value)[:config['n_sites']], batches, restarted, next_id

    @torch.no_grad()
    def refreshObjective(self):
        """Rescore S sites and the incumbent in the current model context (S+1 calls).

        Rerank sites; select the incumbent with strict improvement (ties keep its
        weights). Rebuild bestModel from CURRENT p/config/buffers and selected
        weights. Keep site IDs, positions, radii, failures, RNG, epoch, initialState,
        and training history. Rank changes may change which sites are elite next.
        Leave the live model at the new best current site. Return None.

        Success increments objectiveVersion, counts evaluations, and appends a
        separate refreshHistory record. Works before the first step. Failure restores
        live weights and publishes nothing; fix/restore the objective and refresh
        again before training. No optimization, backward, policies, or RNG draws.
        """
        self._check_parameter_references()
        original, p_value = self._pack_parameters(), self._p_snapshot()
        try:
            candidates = torch.cat([self.positions, self.bestPosition[None]])
            values = self._evaluate_positions(candidates)
            sites = sorted([replace(site, value=float(value)) for site, value in zip(self._sites, values[:-1])],
                           key=lambda site: -site.value)
            best_position, best_value = self.bestPosition, float(values[-1])
            if sites[0].value > best_value:
                best_position, best_value = sites[0].position.clone(), sites[0].value
            best_model = self._snapshot_at(best_position)
            batches = [self._evaluation_batch(candidates[:-1], values[:-1], 'site',
                                              [site.id for site in self._sites], [-1] * len(sites)),
                       self._evaluation_batch(candidates[-1:], values[-1:], 'incumbent', [-1], [-1])]
            total = self.totalEvaluations + len(candidates)
            record = self._make_record(self.epoch, 'refresh', sites, best_position, best_value,
                                       p_value, batches, total, objective_before=sites[0].value,
                                       version=self.objectiveVersion + 1)
            self.model.setParams(sites[0].position)
        except Exception:
            self.model.setParams(original)
            raise
        self._sites = sites
        self.bestPosition, self.bestValue, self.bestModel = best_position, best_value, best_model
        self.currentValue, self.currentP = sites[0].value, p_value
        self.objectiveVersion += 1
        self.totalEvaluations = total
        self.refreshHistory.append(record)

    def _sample_global(self, count):
        """Uniform candidates across the full bounds, independent of init_spread."""
        return (self._lower + self._random((count, self.numParameters))
                * (self._upper - self._lower)).clamp(self._lower, self._upper)

    @torch.no_grad()
    def _evaluate_positions(self, positions):
        """Evaluate absolute weights, validating scores and always restoring the model.

        Accept a Python real (excluding bool), or a zero-dimensional real floating
        Torch tensor. Reject invalid types/shapes with TypeError/ValueError and
        NaN/inf with FloatingPointError. Return CPU float64 [candidate] scores.
        """
        if not callable(self.objective):
            raise ValueError('Supply objective(model) before training or refreshing.')
        original, values = self._pack_parameters(), []
        try:
            for position in positions:
                self.model.setParams(position)
                value = self.objective(self.model)
                if isinstance(value, torch.Tensor):
                    if not value.is_floating_point():
                        raise TypeError('Bee objective must be real floating, not complex/integer/bool.')
                    if value.ndim != 0:
                        raise ValueError('Bee objective must be a scalar (zero-dimensional) tensor.')
                    value = float(value.detach())
                elif isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError('Bee objective must return a real scalar or floating Torch scalar.')
                if not isfinite(value):
                    raise FloatingPointError('Bee objective returned NaN or infinity.')
                values.append(float(value))
        finally:
            self.model.setParams(original)
        return torch.tensor(values, dtype=torch.float64, device='cpu')

    def _snapshot_at(self, position):
        """Copy the current model context and install independent incumbent weights."""
        snapshot = deepcopy(self.model)
        snapshot.setParams(position)
        return snapshot

    @staticmethod
    def _evaluation_batch(positions, values, kind, site_ids, parent_ids):
        """Describe one scored group; _make_record copies it into CPU history."""
        return dict(positions=positions, objectives=values, kinds=(kind,) * len(values),
                    site_ids=torch.tensor(site_ids, dtype=torch.int64, device='cpu'),
                    parent_site_ids=torch.tensor(parent_ids, dtype=torch.int64, device='cpu'))

    def _make_record(self, epoch, event, sites, best_position, best_value, p_value,
                     batches, total, *, objective_before, restarted=(), version=None):
        """Create the full independent CPU history record; no objective calls.

        S retained sites, D parameters, T evaluated candidates in THIS event:
            positions [S,D], site_objectives/site_ids/neighborhood_radii/
            stagnation_counts/elite_mask [S]; best_position [D].
            parameter_mean/parameter_variance [D] summarize retained sites only.
            evaluations: positions [T,D], objectives [T], kinds tuple[str,...],
                site_ids/parent_site_ids [T]. Kinds: initial/forager/restart/scout,
                or site/incumbent during refresh. Foragers keep their parent's ID;
                restart groups share a new ID; each scout has a new ID. Parent -1
                means no local-search parent; incumbent has site_id=-1 as well.
            restarted_site_ids [R]: abandoned OLD IDs, including discarded restarts.
        objective=current site maximum, best_objective=historical incumbent,
        loss=-objective, best_site=0 (rank), objective_mean/std (denominator S).
        objective_evaluations=T; total_evaluations includes initialization/refresh.
        Initial-state scoring is logged in initialState, not duplicated in history.
        After refresh-before-training, initialState has T=0 (scores already cached).
        All tensor storage is detached and owned by the record. No gradients exist
        for Bees; the weight and trial histories support later population plots.
        """
        positions = torch.stack([site.position for site in sites]).detach().cpu().clone()
        values = torch.tensor([site.value for site in sites], dtype=torch.float64, device='cpu')
        evaluations = dict(positions=torch.empty((0, self.numParameters), dtype=self.dtype, device='cpu'),
                           objectives=torch.empty(0, dtype=torch.float64, device='cpu'), kinds=(),
                           site_ids=torch.empty(0, dtype=torch.int64, device='cpu'),
                           parent_site_ids=torch.empty(0, dtype=torch.int64, device='cpu'))
        if batches:
            for key in ('positions', 'objectives', 'site_ids', 'parent_site_ids'):
                evaluations[key] = torch.cat([batch[key].detach().cpu() for batch in batches]).clone()
            evaluations['kinds'] = tuple(kind for batch in batches for kind in batch['kinds'])
        return dict(epoch=epoch, event=event,
                    objective_version=self.objectiveVersion if version is None else version,
                    p=p_value, objective_before=objective_before,
                    objective=sites[0].value, best_objective=best_value, loss=-sites[0].value,
                    best_site=0, objective_mean=float(values.mean()),
                    objective_std=float(values.std(unbiased=False)), positions=positions,
                    site_objectives=values, site_ids=torch.tensor([site.id for site in sites], dtype=torch.int64, device='cpu'),
                    neighborhood_radii=torch.tensor([site.radius for site in sites], dtype=torch.float64, device='cpu'),
                    stagnation_counts=torch.tensor([site.failures for site in sites], dtype=torch.int64, device='cpu'),
                    elite_mask=torch.arange(len(sites), device='cpu') < self.optimConfig['n_elite_sites'],
                    best_position=best_position.detach().cpu().clone(),
                    parameter_mean=positions.double().mean(dim=0),
                    parameter_variance=positions.double().var(dim=0, unbiased=False),
                    evaluations=evaluations, restarted_site_ids=torch.tensor(restarted, dtype=torch.int64, device='cpu'),
                    objective_evaluations=len(evaluations['objectives']), total_evaluations=total)

    def _random(self, shape):
        """Uniform draws on the model device using only the private generator."""
        return torch.rand(shape, dtype=self.dtype, device=self.device, generator=self._generator)

    def _pack_parameters(self):
        """Copy live parameters into one flat vector without an autograd graph."""
        return torch.cat([parameter.detach().reshape(-1) for parameter in self.parameters])

    def _check_parameter_references(self):
        """Reject replacement, reordering, or shape/dtype/device changes before scoring."""
        current = list(self.model.getParams())
        if (len(current) != len(self.parameters)
                or any(a is not b or tuple(a.shape) != info['shape'] or a.dtype != self.dtype
                       or a.device != self.device
                       for a, b, info in zip(current, self.parameters, self.parameterInfo))):
            raise RuntimeError('Model parameter structure changed; rebuild BeeOptimizer.')

    def _p_snapshot(self):
        """Detach configured p as scalar/tuple/None before policies may change it."""
        value = getattr(self.model, 'problemConfig', {}).get('p')
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            return float(value) if value.ndim == 0 else tuple(value.reshape(-1).tolist())
        if isinstance(value, (tuple, list)):
            return tuple(float(item.detach()) if isinstance(item, torch.Tensor) else float(item) for item in value)
        return None if value is None else float(value)

    @staticmethod
    def _parameter_layout(model, parameters):
        """Map getParams() order to named tensors and flat [start, stop) ranges."""
        names = getattr(model, 'parameterNames', None)
        if names is None:
            module = getattr(model, 'model', model)
            named = {id(p): name for name, p in module.named_parameters()} if isinstance(module, torch.nn.Module) else {}
            names = [named.get(id(p), f'parameter_{i}') for i, p in enumerate(parameters)]
        if len(names) != len(parameters):
            raise ValueError('parameterNames must match getParams() order and count.')
        result, start = [], 0
        for name, parameter in zip(names, parameters):
            stop = start + parameter.numel()
            result.append(dict(name=name, shape=tuple(parameter.shape), start=start, stop=stop))
            start = stop
        return result

    @staticmethod
    def _validate_parameters(parameters):
        """Require unique nonempty finite real leaf tensors with one CPU/CUDA dtype."""
        if not parameters or len({id(p) for p in parameters}) != len(parameters):
            raise ValueError('Bee requires nonempty, unique parameter references.')
        for parameter in parameters:
            if (not isinstance(parameter, torch.Tensor) or not parameter.is_floating_point()
                    or parameter.layout != torch.strided or not parameter.is_leaf):
                raise TypeError('Bee parameters must be real floating, strided leaf tensors.')
            if parameter.numel() == 0 or not torch.isfinite(parameter).all():
                raise ValueError('Bee parameter tensors must be nonempty and finite.')
            if parameter.device.type not in ('cpu', 'cuda'):
                raise ValueError('Bee currently supports CPU and CUDA parameter tensors.')
            if parameter.dtype != parameters[0].dtype or parameter.device != parameters[0].device:
                raise ValueError('Bee parameters must share dtype and device.')

    @classmethod
    def _validate_config(cls, config):
        """Fill defaults; reject unknown/nested fields, bools, bad types and ranges.

        Counts/seeds must be Python ints. Other numbers must be finite reals;
        tensors and per-parameter arrays are not accepted. Invalid types raise
        TypeError; unknown fields and invalid values raise ValueError.
        """
        if not isinstance(config, dict):
            raise TypeError('Bee config must be a dictionary.')
        if config.get('optimizerType') != 'Bee':
            raise ValueError("Bee config requires optimizerType='Bee'.")
        if not all(isinstance(key, str) for key in config):
            raise TypeError('Bee config keys must be strings.')
        unknown = set(config) - cls.DEFAULTS.keys() - {'optimizerType'}
        if unknown:
            raise ValueError(f'Unknown Bee config fields: {", ".join(sorted(unknown))}.')
        result = {'optimizerType': 'Bee', **deepcopy(cls.DEFAULTS), **deepcopy(config)}
        for name in ('n_sites', 'n_elite_sites', 'n_foragers_site', 'n_foragers_elite',
                     'n_scouts', 'stagnation_limit', 'seed'):
            value = result[name]
            if name == 'seed' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f'{name} must be a Python int' + (' or None.' if name == 'seed' else '.'))
            minimum = 1 if name in ('n_sites', 'n_foragers_site', 'n_foragers_elite') else 0
            if value < minimum or (name == 'seed' and value >= 2**64):
                raise ValueError('seed must satisfy 0 <= seed < 2**64.' if name == 'seed'
                                 else f'{name} must be >= {minimum}.')
        if result['n_elite_sites'] > result['n_sites']:
            raise ValueError('n_elite_sites must be <= n_sites.')
        for name in ('shrink_factor', 'initial_ngh', 'min_param_value', 'max_param_value', 'init_spread'):
            value = result[name]
            if name == 'init_spread' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f'{name} must be a real number' + (' or None.' if name == 'init_spread' else '.'))
            if not isfinite(value):
                raise ValueError(f'{name} must be finite.')
            if name in ('shrink_factor', 'initial_ngh') and not 0 <= value <= 1:
                raise ValueError(f'{name} must be in [0, 1].')
            if name == 'init_spread' and value < 0:
                raise ValueError('init_spread must be >= 0.')
            result[name] = float(value)
        if (result['min_param_value'] >= result['max_param_value']
                or not isfinite(result['max_param_value'] - result['min_param_value'])):
            raise ValueError('Bee bounds must be strictly ordered with finite width.')
        return result
