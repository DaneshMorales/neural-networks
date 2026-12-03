"""Connect bees_algorithm to model objectives, best models, and plotting history."""

from contextlib import contextmanager
from copy import deepcopy
from math import isfinite
from numbers import Real
from secrets import randbits

from bees_algorithm import BeesAlgorithm, BeesParameters, SearchSpace
from bees_algorithm.algorithm import rank
import numpy as np
import torch

from .optimizer import Optimizer


class _RecordedBeesAlgorithm(BeesAlgorithm):
    """Observe native search results so plots can retain site identities.

    Both hooks call the library unchanged. The returned Bee objects let the
    wrapper associate a promoted site or restart with its previous site, even
    when a global scout displaces it during the same iteration.
    """

    def _local_searches(self, record_foragers):
        """Keep the native local results before global selection discards any."""
        self.local_sites, foragers = super()._local_searches(record_foragers)
        return self.local_sites, foragers

    def _global_search(self):
        """Keep the native scout objects for identity tracking."""
        self.scout_sites = super()._global_search()
        return self.scout_sites


class BeeOptimizer(Optimizer):
    """Maximize objective(model) through bees_algorithm 2.0.0.

    Native settings in the flat optimConfig dictionary:
        optimizerType: 'Bee'                # Required, case-sensitive.
        n_sites: int = 5                    # Retained sites; > 0.
        n_elite_sites: int = 1              # Elite sites; 0..n_sites.
        n_foragers_site: int = 10           # Trials per ordinary site; > 0.
        n_foragers_elite: int = 15          # Trials per elite site; > 0.
        n_scouts: int = 10                  # Additional global trials; >= 0.
        stagnation_limit: int = 10          # Failed searches before restart; >= 0.
        shrink_factor: float = 0.2          # Radius fraction removed; [0, 1].
        initial_ngh: float = 1.0            # Radius / bound half-width; [0, 1].
        min_param_value: float = -10        # Lower bound for every weight/bias.
        max_param_value: float = 10         # Upper bound; > lower bound.
        seed: int | None = None             # Private native RNG seed; 0..2**64-1.

    Wrapper initialization option:
        init_spread: float | None = None    # Initial scout half-width about model.

    Recruitment/count/shrinking fields go directly to BeesParameters. Scalar
    bounds and initial_ngh are repeated over coordinates to build SearchSpace.
    seed goes to BeesAlgorithm; init_spread is implemented only by the wrapper.

    The library owns sampling, recruitment, shrinking, abandonment, selection,
    and best-solution updates. Its NumPy positions are converted directly to
    Torch for objective(model), without backward(). The wrapper only adapts
    initial scouts, records evaluated candidates/site identities, snapshots
    bestModel, and rescores native memories when p changes.

    bees is the native instance, initially None. Construction and train(0) do
    not evaluate CI. First use initializes E*n_foragers_elite +
    (S-E)*n_foragers_site + n_scouts scouts, including the supplied model, then
    retains S sites. init_spread narrows only these initial draws. Native later
    scouts/restarts use the full bounds. Seeds follow the native NumPy search,
    so they do not reproduce the former handwritten Torch implementation.

    positions/siteValues are None until initialization. Thereafter they return
    independent Torch [S,D] positions on the model device / CPU float64 [S]
    scores. siteIds reserves 0..S-1 for initial retained sites; later IDs mark
    restarts/scouts. neighborhoodRadii and stagnationCounts report native
    geometry and failed searches. parameterInfo includes all weights and biases.
    initialState/history/refreshHistory contain detached CPU records described
    by _make_record(). totalEvaluations counts committed objective calls.
    The live model ends at the best current site; bestModel is independent.
    The objective must be deterministic and read-only, using its model argument.
    """

    DEFAULTS = dict(
        n_sites=5,
        n_elite_sites=1,
        n_foragers_site=10,
        n_foragers_elite=15,
        n_scouts=10,
        stagnation_limit=10,
        shrink_factor=0.2,
        initial_ngh=1.0,
        min_param_value=-10.0,
        max_param_value=10.0,
        init_spread=None,
        seed=None,
    )

    def __init__(
        self,
        model,
        optimConfig,
        *,
        objective=None,
        continuationPolicy=None,
        graphingPolicy=None,
    ):
        """Store the model/configuration and defer native initialization.

        Args:
            model: Object with getParams() returning live real floating leaf
                tensors and setParams(flat_tensor) copying absolute weights.
                Tensors must share dtype/device; identities and grads are kept.
            optimConfig (dict): Flat native/wrapper settings listed above.
            objective (Callable | None): Returns a finite Python real number or
                floating zero-dimensional Torch tensor; larger is better.
            continuationPolicy (ContinuationPolicy | None): Optional p controller.
            graphingPolicy (GraphingPolicy | None): Optional monitoring policy.

        Invalid native settings raise pydantic ValidationError (a ValueError).
        Missing model methods, invalid parameters, or wrapper settings raise
        TypeError/ValueError before any objective call.
        """
        config, native_parameters = self._validate_config(optimConfig)
        if objective is not None and not callable(objective):
            raise TypeError('objective must be callable or None.')
        if not callable(getattr(model, 'getParams', None)) or not callable(
            getattr(model, 'setParams', None)
        ):
            raise TypeError('Bee requires getParams() and setParams(position).')
        self.parameters = list(model.getParams())
        self._validate_parameters(self.parameters)
        self.dtype, self.device = (
            self.parameters[0].dtype,
            self.parameters[0].device,
        )
        self.parameterInfo = self._parameter_layout(model, self.parameters)
        self.numParameters = self.parameterInfo[-1]['stop']
        self._lower, self._upper = (
            config['min_param_value'],
            config['max_param_value'],
        )
        width = self._upper - self._lower
        limits = torch.tensor(
            [self._lower, self._upper, width], dtype=self.dtype
        )
        if not torch.isfinite(limits).all() or not limits[0] < limits[1]:
            raise ValueError(
                'Bee bounds must have finite positive width in the parameter dtype.'
            )
        initial = self._pack_parameters()
        if ((initial < self._lower) | (initial > self._upper)).any():
            raise ValueError('Bee bounds must contain the starting weights.')
        self._space = SearchSpace(
            lower=[self._lower] * self.numParameters,
            upper=[self._upper] * self.numParameters,
            initial_ngh=[config['initial_ngh']] * self.numParameters,
        )
        super().__init__(
            model,
            config,
            objective=objective,
            continuationPolicy=continuationPolicy,
            graphingPolicy=graphingPolicy,
        )
        self._native_parameters = native_parameters
        self.seed = randbits(64) if config['seed'] is None else config['seed']
        self._initial = initial.cpu().numpy().copy()
        self.initialRadius = config['initial_ngh'] * width / 2
        self.bees = None
        # Native Bee objects have no IDs; map object identity to stable plot IDs.
        self._site_ids, self._nextSiteId = {}, config['n_sites']
        self._batches, self._labels = [], []
        self._initializing = False
        self.bestPosition, self.bestValue = initial.clone(), None
        self.currentValue = self.currentP = None
        self.objectiveVersion = self.totalEvaluations = 0
        self.initialState = None
        self.refreshHistory = []

    @property
    def positions(self):
        """Return independent Torch [S,D] native site positions, or None initially."""
        if self.bees is None:
            return None
        return torch.as_tensor(
            np.stack([s.position for s in self.bees._sites]),
            dtype=self.dtype,
            device=self.device,
        )

    @property
    def siteValues(self):
        """Return CPU float64 [S] native CI scores, or None before initialization."""
        if self.bees is None:
            return None
        return torch.tensor(
            [s.score for s in self.bees._sites],
            dtype=torch.float64,
            device='cpu',
        )

    @property
    def siteIds(self):
        """Return CPU [S] stable IDs; reserve initial IDs before initialization."""
        if self.bees is None:
            return torch.arange(self._native_parameters.n_sites, device='cpu')
        return torch.tensor(
            [self._site_ids[id(s)] for s in self.bees._sites],
            dtype=torch.int64,
            device='cpu',
        )

    @property
    def neighborhoodRadii(self):
        """Return CPU [S] absolute half-widths from native neighbourhood fractions."""
        if self.bees is None:
            return torch.full(
                (self._native_parameters.n_sites,),
                self.initialRadius,
                dtype=torch.float64,
                device='cpu',
            )
        return torch.tensor(
            [
                s.ngh[0] * (self._upper - self._lower) / 2
                for s in self.bees._sites
            ],
            dtype=torch.float64,
            device='cpu',
        )

    @property
    def stagnationCounts(self):
        """Return CPU [S] failed-search counts from native remaining lives (ttl)."""
        if self.bees is None:
            return torch.zeros(
                self._native_parameters.n_sites, dtype=torch.int64, device='cpu'
            )
        return torch.tensor(
            [
                self._native_parameters.stagnation_limit - s.ttl
                for s in self.bees._sites
            ],
            dtype=torch.int64,
            device='cpu',
        )

    @torch.no_grad()
    def _step(self):
        """Call bees.step() once, update bestModel, and append one history record.

        Initialize the native library on first use. Tag objective calls with site
        IDs, then observe returned local/scout objects to retain those identities
        after selection. No search decision is implemented here. The first update
        costs two native evaluation budgets; later updates cost one.

        Failures restore native sites/best/RNG and model weights; no completed
        record is appended. Objective-side external mutations are not restored.
        Epoch increments and policy calls belong to the shared step() method.
        """
        self._check_parameter_references()
        p_value = self._p_snapshot()
        initial_record = self.initialState
        total = self.totalEvaluations
        with self._restore_on_failure():
            if self.bees is None:
                self._initialize_library()
                total += sum(len(b['objectives']) for b in self._batches)
            if initial_record is None:
                initial_record = self._make_record(
                    self.epoch,
                    'initial',
                    p_value,
                    total,
                    objective_before=self._batches[0]['objectives'][0].item()
                    if self._batches
                    else self.bees._sites[0].score,
                )
            before = (
                initial_record['objective_before']
                if self.bestValue is None
                else self.bees._sites[0].score
            )
            self._batches = []
            local_ids, scout_ids, restarted = self._prepare_labels()
            self.bees.step()
            self._site_ids = {
                id(site): site_id
                for site, site_id in zip(
                    self.bees.local_sites + self.bees.scout_sites,
                    local_ids + scout_ids,
                )
            }
            total += sum(len(b['objectives']) for b in self._batches)
            record = self._make_record(
                self.epoch + 1,
                'update',
                p_value,
                total,
                objective_before=before,
                restarted=restarted,
            )
            best_model = self.bestModel
            if (
                self.bestValue is None
                or record['best_objective'] > self.bestValue
            ):
                best_model = self._snapshot_at(record['best_position'])
            self.model.setParams(record['positions'][0].to(self.device))
        self._publish(record, best_model)
        self.initialState = initial_record
        self.history.append(record)
        self._batches = []
        return record

    @torch.no_grad()
    def refreshObjective(self):
        """Rescore native sites and incumbent at current p; keep geometry and RNG.

        Existing population: S+1 objective calls, native ranking, preserved IDs,
        radii, and ttl. Before first use: initialize the library instead, at one
        native evaluation budget. Commit one refreshHistory record and increment
        objectiveVersion; do not optimize or rewrite earlier history.
        """
        self._check_parameter_references()
        with self._restore_on_failure():
            self._batches = []
            if self.bees is None:
                self._initialize_library()
            else:
                sites = [site.copy() for site in self.bees._sites]
                ids = self.siteIds.tolist()
                self._labels = [
                    ('site', ids, [-1] * len(ids)),
                    ('incumbent', [-1], [-1]),
                ]
                values = self._evaluate_candidates(
                    np.stack([s.position for s in sites])
                )
                incumbent = self.bees._best.copy()
                incumbent.score = self._evaluate_candidates(
                    incumbent.position[None]
                )[0]
                for site, value in zip(sites, values):
                    site.score = value
                self._site_ids = {
                    id(site): site_id for site, site_id in zip(sites, ids)
                }
                self.bees._sites = rank(sites)
                self.bees._best = rank([incumbent, *sites])[0].copy()
            total = self.totalEvaluations + sum(
                len(b['objectives']) for b in self._batches
            )
            record = self._make_record(
                self.epoch,
                'refresh',
                self._p_snapshot(),
                total,
                objective_before=self.bees._sites[0].score,
                version=self.objectiveVersion + 1,
            )
            best_model = self._snapshot_at(record['best_position'])
            self.model.setParams(record['positions'][0].to(self.device))
        self._publish(record, best_model)
        self.objectiveVersion += 1
        self.refreshHistory.append(record)
        self._batches = []

    def _initialize_library(self):
        """Construct native search, then associate retained initial sites with logs."""
        self._initializing = True
        self._batches = []
        self.bees = _RecordedBeesAlgorithm(
            self._evaluate_candidates,
            self._space,
            self._native_parameters,
            direction='maximize',
            vectorized=True,
            seed=self.seed,
        )
        self._initializing = False
        self._site_ids = {
            id(site): index for index, site in enumerate(self.bees._sites)
        }
        # Initial scouts not retained as sites have ID -1; no ancestry is invented.
        available = list(range(len(self._initial_positions)))
        for index, site in enumerate(self.bees._sites):
            row = next(
                i
                for i in available
                if np.array_equal(self._initial_positions[i], site.position)
            )
            self._batches[0]['site_ids'][row] = index
            available.remove(row)
        self._initial_positions = None

    def _prepare_labels(self):
        """Label upcoming native evaluations; do not sample or select candidates."""
        local_ids, restarted = [], []
        self._labels = []
        for site, count in zip(
            self.bees._sites, self.bees.parameters.n_foragers_per_site
        ):
            parent = self._site_ids[id(site)]
            kind, site_id = 'forager', parent
            if site.ttl == 0:
                kind, site_id = 'restart', self._nextSiteId
                self._nextSiteId += 1
                restarted.append(parent)
            local_ids.append(site_id)
            self._labels.append((kind, [site_id] * count, [parent] * count))
        scouts = list(
            range(
                self._nextSiteId,
                self._nextSiteId + self.bees.parameters.n_scouts,
            )
        )
        self._nextSiteId += len(scouts)
        if scouts:
            self._labels.append(('scout', scouts, [-1] * len(scouts)))
        return local_ids, scouts, restarted

    @torch.no_grad()
    def _evaluate_candidates(self, positions):
        """Score native NumPy [T,D] positions, log them, and return Python scores.

        Only initial draws are rescaled by init_spread; their first row is the
        supplied model. Each batch converts to the model's Torch dtype/device
        once. Scores must be finite real scalars. Always restore live weights.
        """
        if not callable(self.objective):
            raise ValueError(
                'Supply objective(model) before training or refreshing.'
            )
        if self._initializing:
            spread = self.optimConfig['init_spread']
            if spread is not None:
                lower = np.maximum(self._initial - spread, self._lower)
                upper = np.minimum(self._initial + spread, self._upper)
                positions -= self._lower
                positions *= (upper - lower) / (self._upper - self._lower)
                positions += lower
            positions[0] = self._initial
            self._initial_positions = positions
            label = ('initial', [-1] * len(positions), [-1] * len(positions))
        else:
            label = self._labels.pop(0)
        original = self._pack_parameters()
        tensors = torch.as_tensor(
            positions, dtype=self.dtype, device=self.device
        )
        values = []
        try:
            for position in tensors:
                self.model.setParams(position)
                value = self.objective(self.model)
                if isinstance(value, torch.Tensor):
                    if not value.is_floating_point() or value.ndim != 0:
                        raise TypeError(
                            'Bee objective must return a real floating Torch scalar.'
                        )
                    value = value.detach()
                elif isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError('Bee objective must return a real scalar.')
                value = float(value)
                if not isfinite(value):
                    raise FloatingPointError(
                        'Bee objective returned NaN or infinity.'
                    )
                values.append(value)
        finally:
            self.model.setParams(original)
        kind, ids, parents = label
        self._batches.append(
            dict(
                positions=tensors.detach().cpu().clone(),
                objectives=torch.tensor(
                    values, dtype=torch.float64, device='cpu'
                ),
                kinds=(kind,) * len(values),
                site_ids=torch.tensor(ids, dtype=torch.int64, device='cpu'),
                parent_site_ids=torch.tensor(
                    parents, dtype=torch.int64, device='cpu'
                ),
            )
        )
        return values

    @contextmanager
    def _restore_on_failure(self):
        """Restore native state and model weights if a step or rescore fails."""
        original = self._pack_parameters()
        native, ids, next_id = self.bees, self._site_ids, self._nextSiteId
        if native is not None:
            saved = (
                native._sites,
                native._best,
                native._iteration,
                deepcopy(native._sampler.rng.bit_generator.state),
            )
        try:
            yield
        except Exception:
            self.bees, self._site_ids, self._nextSiteId = native, ids, next_id
            if native is not None:
                native._sites, native._best, native._iteration, rng = saved
                native._sampler.rng.bit_generator.state = rng
            self._initializing = False
            self._initial_positions = None
            self._batches, self._labels = [], []
            self.model.setParams(original)
            raise

    def _snapshot_at(self, position):
        """Copy current model context and load independent best weights."""
        snapshot = deepcopy(self.model)
        snapshot.setParams(position.to(self.device))
        return snapshot

    def _publish(self, record, best_model):
        """Publish current/best scores only after the complete record succeeds."""
        self.bestPosition = record['best_position'].to(self.device).clone()
        self.bestValue, self.bestModel = record['best_objective'], best_model
        self.currentValue, self.currentP = record['objective'], record['p']
        self.totalEvaluations = record['total_evaluations']

    def _make_record(
        self,
        epoch,
        event,
        p_value,
        total,
        *,
        objective_before,
        restarted=(),
        version=None,
    ):
        """Return detached CPU history from native state and logged evaluations.

        S sites, D parameters, T evaluated candidates in this event:
            positions [S,D]; site_objectives/site_ids/neighborhood_radii/
            stagnation_counts/elite_mask [S]; best_position [D].
            parameter_mean/parameter_variance [D] describe retained sites.
            evaluations: positions [T,D], objectives [T], kinds tuple[str,...],
                site_ids/parent_site_ids [T]. Kinds are initial/forager/restart/
                scout/site/incumbent. Initial scouts not retained have site_id=-1.
            restarted_site_ids: abandoned old IDs, even if their restart is lost.
        Scalar fields: epoch/event/objective_version/p, objective_before,
        objective (current best), best_objective, loss=-objective, best_site=0,
        objective_mean/std, objective_evaluations, and total_evaluations.
        Later steps cannot rewrite these tensors. History stays in memory;
        no files are written.
        """
        sites, best = self.bees._sites, self.bees.best
        positions = torch.as_tensor(
            np.stack([s.position for s in sites]),
            dtype=self.dtype,
            device='cpu',
        )
        values = torch.tensor(
            [s.score for s in sites], dtype=torch.float64, device='cpu'
        )
        evaluations = dict(
            positions=torch.empty(
                (0, self.numParameters), dtype=self.dtype, device='cpu'
            ),
            objectives=torch.empty(0, dtype=torch.float64, device='cpu'),
            kinds=(),
            site_ids=torch.empty(0, dtype=torch.int64, device='cpu'),
            parent_site_ids=torch.empty(0, dtype=torch.int64, device='cpu'),
        )
        if self._batches:
            for key in (
                'positions',
                'objectives',
                'site_ids',
                'parent_site_ids',
            ):
                evaluations[key] = torch.cat(
                    [b[key] for b in self._batches]
                ).clone()
            evaluations['kinds'] = tuple(
                k for b in self._batches for k in b['kinds']
            )
        variance, mean = torch.var_mean(
            positions.double(), dim=0, unbiased=False
        )
        return dict(
            epoch=epoch,
            event=event,
            objective_version=self.objectiveVersion
            if version is None
            else version,
            p=p_value,
            objective_before=objective_before,
            objective=sites[0].score,
            best_objective=best.score,
            loss=-sites[0].score,
            best_site=0,
            objective_mean=float(values.mean()),
            objective_std=float(values.std(unbiased=False)),
            positions=positions,
            site_objectives=values,
            site_ids=self.siteIds,
            neighborhood_radii=self.neighborhoodRadii,
            stagnation_counts=self.stagnationCounts,
            elite_mask=torch.arange(len(sites), device='cpu')
            < self.bees.parameters.n_elite_sites,
            best_position=torch.tensor(
                best.position, dtype=self.dtype, device='cpu'
            ),
            parameter_mean=mean,
            parameter_variance=variance,
            evaluations=evaluations,
            restarted_site_ids=torch.tensor(
                restarted, dtype=torch.int64, device='cpu'
            ),
            objective_evaluations=len(evaluations['objectives']),
            total_evaluations=total,
        )

    @classmethod
    def _validate_config(cls, config):
        """Validate native settings with BeesParameters and wrapper scalars locally."""
        if not isinstance(config, dict) or config.get('optimizerType') != 'Bee':
            raise ValueError(
                "Bee requires a config dictionary with optimizerType='Bee'."
            )
        unknown = set(config) - cls.DEFAULTS.keys() - {'optimizerType'}
        if unknown:
            raise ValueError(f'Unknown Bee config fields: {unknown}.')
        config = {**cls.DEFAULTS, **config}
        native = BeesParameters.model_validate(
            {name: config[name] for name in BeesParameters.model_fields},
            strict=True,
        )
        for name in (
            'min_param_value',
            'max_param_value',
            'initial_ngh',
            'init_spread',
        ):
            value = config[name]
            if value is None and name == 'init_spread':
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f'{name} must be a real number.')
            if not isfinite(value):
                raise ValueError(f'{name} must be finite.')
            if name == 'init_spread' and value < 0:
                raise ValueError('init_spread must be nonnegative.')
            config[name] = float(value)
        seed = config['seed']
        if seed is not None and (
            type(seed) is not int or not 0 <= seed < 2**64
        ):
            raise ValueError(
                'seed must be a Python int in [0, 2**64), or None.'
            )
        return config, native

    def _p_snapshot(self):
        """Detach configured p as scalar/tuple/None before policies may change it."""
        value = getattr(self.model, 'problemConfig', {}).get('p')
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            return (
                float(value)
                if value.ndim == 0
                else tuple(value.reshape(-1).tolist())
            )
        if isinstance(value, (tuple, list)):
            return tuple(
                float(item.detach())
                if isinstance(item, torch.Tensor)
                else float(item)
                for item in value
            )
        return None if value is None else float(value)
