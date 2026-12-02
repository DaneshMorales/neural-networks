"""Global-best PSO in Torch: swarm updates, incumbent selection, and history."""
from copy import deepcopy
from math import isfinite
from numbers import Real
from sys import float_info

import torch

from .optimizer import Optimizer


class PSOOptimizer(Optimizer):
    """Maximize objective(model) using synchronous particle swarm optimization.

    optimConfig = {
        optimizerType: 'PSO',
        num_particles: int = 100,          # Candidate weight vectors; >= 1.
        inertial_weight: float = 0.9,      # Previous-velocity multiplier; >= 0.
        cognitive_coefficient: float = 1,  # Pull toward personal best; >= 0.
        social_coefficient: float = 1,     # Pull toward swarm best; >= 0.
        min_param_value: float = -10,      # Inclusive lower bound on every weight.
        max_param_value: float = 10,       # Inclusive upper bound; > lower bound.
        init_spread: float | None = None,  # Initial half-width about live weights; >= 0.
        max_velocity: float | None = None, # Optional per-coordinate speed cap; >= 0.
        seed: int | None = None,           # Local RNG seed; 0 <= value < 2**64.
    }

    Particle index is a permanent identity, never a fitness ranking. Flattening
    follows getParams() order, with each tensor flattened in row-major order.
    positions/velocities/personalBestPositions: live [particle, parameter] tensors.
    particleValues/personalBestValues: CPU float64 [particle] scores, initially None.
    bestPosition/bestValue/bestModel: independent best-so-far weights/score/model.
    currentValue/currentP: current population's best score and its detached p.
    parameterInfo: tensor names, shapes, and flattened [start, stop) ranges.
    initialState/history/refreshHistory: detached CPU snapshots; see _make_record().

    The live model ends at the best CURRENT particle. getBestModel() returns the
    best candidate found across updates at this objective. All objective calls
    run without autograd; existing requires_grad flags and .grad fields are kept.
    The objective must be deterministic and read-only apart from evaluating the
    supplied model; it owns channel/Kraus calculation and model train/eval mode.
    """

    DEFAULTS = dict(num_particles=100, inertial_weight=0.9,
                    cognitive_coefficient=1.0, social_coefficient=1.0,
                    min_param_value=-10.0, max_param_value=10.0,
                    init_spread=None, max_velocity=None, seed=None)

    def __init__(self, model, optimConfig, *, objective=None,
                 continuationPolicy=None, graphingPolicy=None):
        """Validate and initialize positions/velocities without evaluating CI.

        Require callable getParams()/setParams(), unique nonempty real floating
        leaf tensors, common dtype/device (CPU or CUDA), and finite initial weights
        within bounds. Particle 0 starts at those exact weights. Other particles
        are uniform in the bounds, or in their intersection with weight +/-
        init_spread. Initial velocities are uniform in +/- bound width (or
        +/- min(init_spread, bound width)), then max_velocity is applied.

        Use a private Torch generator; seed=None chooses a fresh seed exposed as
        self.seed. No global RNG, parameter, or gradient mutation occurs here.
        Wrong types raise TypeError; invalid values/ranges raise ValueError.
        """
        config = self._validate_config(optimConfig)
        if objective is not None and not callable(objective):
            raise TypeError('objective must be callable or None.')
        if not callable(getattr(model, 'getParams', None)) or not callable(getattr(model, 'setParams', None)):
            raise TypeError('PSO requires model.getParams() and model.setParams(position).')
        parameters = list(model.getParams())
        self._validate_parameters(parameters)
        self.parameters = parameters
        self.dtype, self.device = parameters[0].dtype, parameters[0].device
        self.parameterInfo = self._parameter_layout(model, parameters)
        self.numParameters = self.parameterInfo[-1]['stop']
        self._lower, self._upper = config['min_param_value'], config['max_param_value']
        width = self._upper - self._lower
        limits = [self._lower, self._upper, width]
        if config['max_velocity'] is not None:
            limits.append(config['max_velocity'])
        if not torch.isfinite(torch.tensor(limits, dtype=self.dtype)).all():
            raise ValueError('Bounds, their width, and max_velocity must fit the parameter dtype.')
        if not torch.tensor(self._lower, dtype=self.dtype) < torch.tensor(self._upper, dtype=self.dtype):
            raise ValueError('Bounds must remain distinct in the parameter dtype.')
        initial = self._pack_parameters()
        if ((initial < self._lower) | (initial > self._upper)).any():
            raise ValueError('PSO bounds must include the starting model weights.')
        super().__init__(model, config, objective=objective,
                         continuationPolicy=continuationPolicy, graphingPolicy=graphingPolicy)
        self._generator = torch.Generator(device=self.device)
        self.seed = self._generator.seed() if config['seed'] is None else config['seed']
        self._generator.manual_seed(self.seed)
        shape = (config['num_particles'], self.numParameters)
        radius = width if config['init_spread'] is None else min(config['init_spread'], width)
        lower = (initial - radius).clamp_min(self._lower)
        upper = (initial + radius).clamp_max(self._upper)
        self.positions = (lower + self._random(shape) * (upper - lower)).clamp_(self._lower, self._upper)
        self.positions[0].copy_(initial)
        self.velocities = (2 * self._random(shape) - 1) * radius
        if config['max_velocity'] is not None:
            self.velocities.clamp_(-config['max_velocity'], config['max_velocity'])
        self.personalBestPositions = self.positions.clone()
        self.particleValues = self.personalBestValues = None
        self.bestPosition, self.bestValue = initial.clone(), None
        self.currentValue = self.currentP = None
        self.objectiveVersion = 0
        self.initialState = None
        self.refreshHistory = []

    @torch.no_grad()
    def _step(self):
        """Evaluate/move the swarm once, update bestModel, and append one record.

        First call: score every initial particle, including the starting model,
        and seed personal/global bests BEFORE moving. All particles then use the
        same previous global best. Score moved particles; strictly better scores
        replace personal/global memories. Ties retain their earlier snapshots.
        Leave the model at the best moved particle, not necessarily bestModel.

        Success commits swarm state, bestModel/bestValue, and one CPU history
        record. First success also saves the pre-move initialState. No epoch
        increment or policy call occurs here; step() owns them. First update
        costs 2*N objective calls; later updates cost N (cached initial scores).

        On failure restore live weights and the local RNG; leave published swarm
        state, bestModel, history, and counters unchanged. Exceptions propagate.
        Objective-side mutations to config/buffers/external state are not undone.
        """
        self._check_parameter_references()
        p_value = self._p_snapshot()
        original, rng_state = self._pack_parameters(), self._generator.get_state()
        try:
            values = self.particleValues
            personal_positions, personal_values = self.personalBestPositions, self.personalBestValues
            best_position, best_value = self.bestPosition, self.bestValue
            if values is None:
                values = self._evaluate_positions(self.positions)
                personal_values = values.clone()
                index = int(values.argmax())
                best_position, best_value = self.positions[index].clone(), float(values[index])
                before_value = float(values[0])  # The supplied model is particle 0.
            else:
                before_value = float(values.max())  # Live model is the best current particle.
            initial_record = self.initialState
            if initial_record is None:
                initial_record = self._make_record(
                    self.epoch, 'initial', self.positions, self.velocities, values,
                    personal_positions, personal_values, best_position, best_value, p_value,
                    objective_before=before_value)
            positions, velocities = self._advance(best_position)
            values = self._evaluate_positions(positions)
            improved = values > personal_values
            personal_positions = torch.where(improved.to(self.device)[:, None], positions, personal_positions)
            personal_values = torch.where(improved, values, personal_values)
            index = int(personal_values.argmax())
            if float(personal_values[index]) > best_value:
                best_position, best_value = personal_positions[index].clone(), float(personal_values[index])
            best_model = self.bestModel
            if self.bestValue is None or best_value > self.bestValue:
                best_model = self._snapshot_at(best_position)
            record = self._make_record(
                self.epoch + 1, 'update', positions, velocities, values,
                personal_positions, personal_values, best_position, best_value, p_value,
                objective_before=before_value)
            self.model.setParams(positions[record['best_particle']])
        except Exception:
            self._generator.set_state(rng_state)
            self.model.setParams(original)
            raise
        self.positions, self.velocities, self.particleValues = positions, velocities, values
        self.personalBestPositions, self.personalBestValues = personal_positions, personal_values
        self.bestPosition, self.bestValue, self.bestModel = best_position, best_value, best_model
        self.currentValue, self.currentP = record['objective'], p_value
        self.initialState = initial_record
        self.history.append(record)
        return record

    @torch.no_grad()
    def pattern_search(self, *, mesh_start=0.5, mesh_stop=1e-4, max_evaluations=100_000):
        """Refine the PSO winner with bounded coordinate polls at the current objective.

        Call after train(). A poll tests both signs of each coordinate from one
        center, retaining the first strict maximum. The budget counts feasible
        trials and can end a poll early. Return the trial scores and poll history.
        getBestModel(), bestPosition and bestValue include the refinement after
        success. The swarm and its generation history remain available for PSO.
        """
        if self.bestValue is None:
            raise ValueError('Evaluate the swarm before running pattern search.')
        if self._p_snapshot() != self.currentP:
            raise ValueError('The channel parameter changed; call refreshObjective() first.')
        for mesh_value in (mesh_start, mesh_stop):
            if isinstance(mesh_value, bool) or not isinstance(mesh_value, Real):
                raise TypeError('Mesh sizes must be real numbers.')
            if not isfinite(mesh_value) or mesh_value <= 0:
                raise ValueError('Mesh sizes must be finite and positive.')
        if mesh_stop > mesh_start:
            raise ValueError('mesh_stop must be at most mesh_start.')
        if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int):
            raise TypeError('max_evaluations must be a Python int.')
        if max_evaluations < 0:
            raise ValueError('max_evaluations must be nonnegative.')

        candidate_model = self.getBestModel()
        center, rate, mesh = self.bestPosition.clone(), self.bestValue, float(mesh_start)
        trial_rates, poll_meshes = [], []
        poll_counts, poll_best = [0], [rate]
        while mesh >= mesh_stop and len(trial_rates) < max_evaluations:
            best_position, best_rate = center, rate
            for coordinate, current in enumerate(center.tolist()):
                for sign in (-1, 1):
                    value = current + sign * mesh
                    if self._lower <= value <= self._upper:
                        candidate = center.clone()
                        candidate[coordinate] = value
                        candidate_model.setParams(candidate)
                        score = self._score_model(candidate_model)
                        trial_rates.append(score)
                        if score > best_rate:
                            best_position, best_rate = candidate, score
                        if len(trial_rates) == max_evaluations:
                            break
                if len(trial_rates) == max_evaluations:
                    break
            poll_counts.append(len(trial_rates))
            poll_best.append(best_rate)
            poll_meshes.append(mesh)
            mesh = min(mesh * 2, float_info.max) if best_rate > rate else mesh / 2
            center, rate = best_position, best_rate

        trace = dict(pattern_evaluation_counts=torch.tensor(poll_counts, dtype=torch.int64),
                     pattern_evaluation_rates=torch.tensor(trial_rates, dtype=torch.float64),
                     pattern_best_rate_by_poll=torch.tensor(poll_best, dtype=torch.float64),
                     pattern_mesh_by_poll=torch.tensor(poll_meshes, dtype=torch.float64),
                     pattern_stop='evaluation budget' if len(trial_rates) == max_evaluations else 'mesh tolerance')
        if rate > self.bestValue:
            candidate_model.setParams(center)
            self.bestPosition, self.bestValue, self.bestModel = center, rate, candidate_model
        return trace

    @torch.no_grad()
    def refreshObjective(self):
        """Rescore all retained weights in the CURRENT model's problem context.

        Evaluate N current positions, N personal-best positions, and the incumbent
        (2*N+1 calls). Reselect personal/global bests with strict improvement;
        ties keep earlier memories. Copy bestModel from the current model context,
        loading only retained weights, so old p/config/buffers are not restored.
        Leave the live model at the best CURRENT particle under the new objective.

        Success advances objectiveVersion and appends one separate refreshHistory
        snapshot. Preserve positions, velocities, particle IDs, epoch, initialState,
        and training history. Also works before the first step. Return None.
        On failure restore live weights and leave all caches/logs/version unchanged;
        fix/restore the objective and refresh again before continuing. No policies,
        RNG draws, backward, or optimization update occur here.
        """
        self._check_parameter_references()
        p_value = self._p_snapshot()
        original = self._pack_parameters()
        count = self.positions.shape[0]
        candidates = torch.cat([self.positions, self.personalBestPositions, self.bestPosition[None]])
        scores = self._evaluate_positions(candidates)
        values, personal_values, best_value = scores[:count], scores[count:2 * count], float(scores[-1])
        improved = values > personal_values
        personal_positions = torch.where(improved.to(self.device)[:, None], self.positions, self.personalBestPositions)
        personal_values = torch.where(improved, values, personal_values)
        best_position = self.bestPosition
        index = int(personal_values.argmax())
        if float(personal_values[index]) > best_value:
            best_position, best_value = personal_positions[index].clone(), float(personal_values[index])
        best_model = self._snapshot_at(best_position)
        record = self._make_record(
            self.epoch, 'refresh', self.positions, self.velocities, values,
            personal_positions, personal_values, best_position, best_value, p_value,
            objective_before=float(values.max()), version=self.objectiveVersion + 1)
        try:
            self.model.setParams(self.positions[record['best_particle']])
        except Exception:
            self.model.setParams(original)
            raise
        self.particleValues = values
        self.personalBestPositions, self.personalBestValues = personal_positions, personal_values
        self.bestPosition, self.bestValue, self.bestModel = best_position, best_value, best_model
        self.currentValue, self.currentP = record['objective'], p_value
        self.objectiveVersion += 1
        self.refreshHistory.append(record)

    def _advance(self, best_position):
        """Return moved positions/velocities without mutating published state.

        v = w*v + c1*r1*(personal_best-x) + c2*r2*(global_best-x)
        Independent U[0,1) draws per particle/coordinate/term. Clamp speed if
        requested; clamp positions to bounds and zero outward velocity on coordinates
        that crossed a bound. Reject nonfinite arithmetic before clipping.
        """
        config = self.optimConfig
        velocity = (config['inertial_weight'] * self.velocities
                    + config['cognitive_coefficient'] * self._random(self.positions.shape)
                    * (self.personalBestPositions - self.positions)
                    + config['social_coefficient'] * self._random(self.positions.shape)
                    * (best_position - self.positions))
        if not torch.isfinite(velocity).all():
            raise FloatingPointError('PSO produced nonfinite velocity.')
        if config['max_velocity'] is not None:
            velocity = velocity.clamp(-config['max_velocity'], config['max_velocity'])
        proposed = self.positions + velocity
        if not torch.isfinite(proposed).all():
            raise FloatingPointError('PSO produced nonfinite positions.')
        bounded = proposed.clamp(self._lower, self._upper)
        velocity = velocity.masked_fill(proposed != bounded, 0)
        return bounded, velocity

    @torch.no_grad()
    def _evaluate_positions(self, positions):
        """Score rows using the live model; always restore its original weights.

        Require a callable objective returning a finite real scalar: either a
        zero-dimensional floating Torch tensor or a Python real number (not bool).
        Wrong types/shapes raise TypeError/ValueError; NaN/inf raises
        FloatingPointError. Preserve CI precision as CPU float64 scores.
        """
        if not callable(self.objective):
            raise ValueError('Supply objective(model) before training or refreshing.')
        original = self._pack_parameters()
        values = []
        try:
            for position in positions:
                self.model.setParams(position)
                values.append(self._score_model(self.model))
        finally:
            self.model.setParams(original)
        return torch.tensor(values, dtype=torch.float64)

    def _score_model(self, model):
        value = self.objective(model)
        if isinstance(value, torch.Tensor):
            if not value.is_floating_point():
                raise TypeError('PSO objective must be real floating, not complex/integer/bool.')
            if value.ndim != 0:
                raise ValueError('PSO objective must be a scalar (zero-dimensional) tensor.')
            value = float(value.detach())
        elif isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError('PSO objective must return a real scalar or floating Torch scalar.')
        if not isfinite(value):
            raise FloatingPointError('PSO objective returned NaN or infinity.')
        return float(value)

    def _snapshot_at(self, position):
        """Copy current model context and install independent incumbent weights."""
        snapshot = deepcopy(self.model)
        snapshot.setParams(position)
        return snapshot

    def _make_record(self, epoch, event, positions, velocities, values,
                     personal_positions, personal_values, best_position, best_value, p_value,
                     *, objective_before, version=None):
        """Build an independent CPU snapshot of scores and all retained weights.

        Scalar fields: epoch/event/objective_version/p, objective_before, objective
        (current maximum), best_objective (incumbent), loss=-objective, best_particle
        (current argmax), objective_mean/std (population std, denominator N).
        Tensor fields: positions/velocities/personal_best_positions [N,D],
        particle_objectives/personal_best_objectives [N], best_position [D],
        parameter_mean/parameter_variance [D] (variance denominator N).
        All tensors are detached CPU clones; later steps cannot rewrite them.
        """
        positions = positions.detach().cpu().clone()
        index = int(values.argmax())
        return dict(epoch=epoch, event=event,
                    objective_version=self.objectiveVersion if version is None else version,
                    p=p_value, objective_before=objective_before,
                    objective=float(values[index]), best_objective=best_value,
                    loss=-float(values[index]), best_particle=index,
                    objective_mean=float(values.mean()), objective_std=float(values.std(unbiased=False)),
                    positions=positions, velocities=velocities.detach().cpu().clone(),
                    particle_objectives=values.detach().cpu().clone(),
                    personal_best_positions=personal_positions.detach().cpu().clone(),
                    personal_best_objectives=personal_values.detach().cpu().clone(),
                    best_position=best_position.detach().cpu().clone(),
                    parameter_mean=positions.double().mean(dim=0),
                    parameter_variance=positions.double().var(dim=0, unbiased=False))

    def _random(self, shape):
        """Draw on the parameters' device using only this optimizer's private RNG."""
        return torch.rand(shape, dtype=self.dtype, device=self.device, generator=self._generator)

    def _pack_parameters(self):
        """Copy the live weights to one flat Torch vector, retaining no graph."""
        return torch.cat([parameter.detach().reshape(-1) for parameter in self.parameters])

    def _check_parameter_references(self):
        """Reject external replacement/reordering or shape/dtype/device changes."""
        current = list(self.model.getParams())
        if (len(current) != len(self.parameters)
                or any(a is not b or tuple(a.shape) != info['shape'] or a.dtype != self.dtype
                       or a.device != self.device
                       for a, b, info in zip(current, self.parameters, self.parameterInfo))):
            raise RuntimeError('Model parameter structure changed; rebuild PSOOptimizer.')

    def _p_snapshot(self):
        """Copy configured p as scalar/tuple/None before continuation can change it."""
        value = getattr(self.model, 'problemConfig', {}).get('p')
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            return float(value) if value.ndim == 0 else tuple(value.reshape(-1).tolist())
        if isinstance(value, (tuple, list)):
            return tuple(float(item.detach()) if isinstance(item, torch.Tensor) else float(item) for item in value)
        return None if value is None else float(value)

    @staticmethod
    def _parameter_layout(model, parameters):
        """Describe getParams() order using tensor names/shapes and flat ranges."""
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
        """Require nonempty unique finite real leaf tensors with one dtype/device."""
        if not parameters or len({id(p) for p in parameters}) != len(parameters):
            raise ValueError('PSO requires nonempty, unique parameter references.')
        for parameter in parameters:
            if (not isinstance(parameter, torch.Tensor) or not parameter.is_floating_point()
                    or parameter.layout != torch.strided or not parameter.is_leaf):
                raise TypeError('PSO parameters must be real floating, strided leaf tensors.')
            if parameter.numel() == 0 or not torch.isfinite(parameter).all():
                raise ValueError('PSO parameter tensors must be nonempty and finite.')
            if parameter.device.type not in ('cpu', 'cuda'):
                raise ValueError('PSO currently supports CPU and CUDA parameter tensors.')
            if parameter.dtype != parameters[0].dtype or parameter.device != parameters[0].device:
                raise ValueError('PSO parameters must share dtype and device.')

    @classmethod
    def _validate_config(cls, config):
        """Normalize flat PSO settings; reject unknown fields and invalid values.

        Require optimizerType='PSO'. Counts/seeds are Python ints, excluding bool.
        Coefficients, limits, and spreads are finite real numbers, excluding bool;
        coefficients/spreads/speed caps are nonnegative. Bounds are strictly ordered
        with finite width. Type errors raise TypeError; unknown keys/ranges raise
        ValueError. No gradients/backpropagation-through-updates option applies.
        """
        if not isinstance(config, dict):
            raise TypeError('PSO config must be a dictionary.')
        if config.get('optimizerType') != 'PSO':
            raise ValueError("PSO config requires optimizerType='PSO'.")
        if not all(isinstance(key, str) for key in config):
            raise TypeError('PSO config keys must be strings.')
        unknown = set(config) - cls.DEFAULTS.keys() - {'optimizerType'}
        if unknown:
            raise ValueError(f'Unknown PSO config fields: {", ".join(sorted(unknown))}.')
        result = {'optimizerType': 'PSO', **deepcopy(cls.DEFAULTS), **deepcopy(config)}
        count, seed = result['num_particles'], result['seed']
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError('num_particles must be a Python int.')
        if count < 1:
            raise ValueError('num_particles must be >= 1.')
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError('seed must be a Python int or None.')
            if not 0 <= seed < 2**64:
                raise ValueError('seed must satisfy 0 <= seed < 2**64.')
        for name in ('inertial_weight', 'cognitive_coefficient', 'social_coefficient',
                     'min_param_value', 'max_param_value', 'init_spread', 'max_velocity'):
            value = result[name]
            if value is None and name in ('init_spread', 'max_velocity'):
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                suffix = ' or None.' if name in ('init_spread', 'max_velocity') else '.'
                raise TypeError(f'{name} must be a real number{suffix}')
            if not isfinite(value):
                raise ValueError(f'{name} must be finite.')
            if name not in ('min_param_value', 'max_param_value') and value < 0:
                raise ValueError(f'{name} must be >= 0.')
            result[name] = float(value)
        if (result['min_param_value'] >= result['max_param_value']
                or not isfinite(result['max_param_value'] - result['min_param_value'])):
            raise ValueError('PSO bounds must be strictly ordered with finite width.')
        return result
