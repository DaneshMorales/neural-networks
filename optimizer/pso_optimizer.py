"""Wrap torch_pso with objective evaluation, history, limits, and continuation."""
from contextlib import contextmanager
from copy import deepcopy
from math import isfinite
from numbers import Real

import torch
from torch_pso import ParticleSwarmOptimizer
from torch_pso.optim.GenericPSO import clone_param_groups

from .optimizer import Optimizer


class PSOOptimizer(Optimizer):
    """Maximize objective(model) using torch_pso.ParticleSwarmOptimizer.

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

    The library owns movement and personal/global best updates. It minimizes
    loss=-objective and updates particles sequentially: a later particle can use
    a global best found earlier in the same step. The wrapper adds starting-model
    inclusion, init_spread, bounds, max_velocity, a private RNG, and logging.

    pso: native torch_pso optimizer, attached to model.getParams() references.
    Particle index is a permanent identity. Flattening follows getParams() order.
    positions/velocities/personalBestPositions: [particle, parameter] readouts.
        These are independent copies; changing them does not move native particles.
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

    @torch.no_grad()
    def __init__(self, model, optimConfig, *, objective=None,
                 continuationPolicy=None, graphingPolicy=None):
        """Validate and initialize positions/velocities without evaluating CI.

        Require callable getParams()/setParams(), unique nonempty real floating
        leaf tensors, common dtype/device (CPU or CUDA), and finite initial weights
        within bounds. Particle 0 starts at those exact weights. Other particles
        are uniform in the bounds, or in their intersection with weight +/-
        init_spread. Initial velocities are uniform in +/- bound width (or
        +/- min(init_spread, bound width)), then max_velocity is applied.

        torch_pso 1.2.1 supplies initialization and stepping. init_spread rescales
        its initial draws; bounds and speed limits are applied before scoring.
        Its random draws run in a private, saved Torch RNG context. seed=None
        chooses a fresh seed exposed as self.seed. No global RNG, parameter,
        or gradient mutation occurs here. Existing seeds reproduce this library
        implementation, not trajectories from the former handwritten algorithm.
        Wrong types raise TypeError; invalid values/ranges raise ValueError.

        Args:
            model: Object providing getParams() and setParams(flat_tensor).
            optimConfig (dict): Flat settings documented on this class.
            objective (Callable | None): objective(model), returning a finite
                Python real number or zero-dimensional floating Torch tensor.
            continuationPolicy (ContinuationPolicy | None): Optional p controller.
            graphingPolicy (GraphingPolicy | None): Optional monitoring policy.
        """
        config = self._validate_config(optimConfig)
        if objective is not None and not callable(objective):
            raise TypeError('objective must be callable or None.')
        if (not callable(getattr(model, 'getParams', None))
                or not callable(getattr(model, 'setParams', None))):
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
        limits = torch.tensor(limits, dtype=self.dtype)
        if not torch.isfinite(limits).all():
            raise ValueError('Bounds, their width, and max_velocity must fit the parameter dtype.')
        if not limits[0] < limits[1]:
            raise ValueError('Bounds must remain distinct in the parameter dtype.')
        initial = self._pack_parameters()
        if ((initial < self._lower) | (initial > self._upper)).any():
            raise ValueError('PSO bounds must include the starting model weights.')
        super().__init__(model, config, objective=objective,
                         continuationPolicy=continuationPolicy, graphingPolicy=graphingPolicy)
        self._generator = torch.Generator(device=self.device)
        self.seed = self._generator.seed() if config['seed'] is None else config['seed']
        self._generator.manual_seed(self.seed)
        radius = width if config['init_spread'] is None else min(config['init_spread'], width)
        lower = (initial - radius).clamp_min(self._lower)
        upper = (initial + radius).clamp_max(self._upper)
        native_fields = ('num_particles', 'inertial_weight', 'cognitive_coefficient',
                         'social_coefficient', 'min_param_value', 'max_param_value')
        with self._library_rng():
            self.pso = ParticleSwarmOptimizer(
                parameters, **{name: config[name] for name in native_fields})
        for index, particle in enumerate(self.pso.particles):
            for position, velocity, info in zip(
                    particle.position[0]['params'],
                    particle.velocity[0]['params'], self.parameterInfo):
                start, stop = info['start'], info['stop']
                low = lower[start:stop].reshape_as(position)
                high = upper[start:stop].reshape_as(position)
                position.sub_(self._lower).div_(width).mul_(high - low).add_(low)
                position.clamp_(self._lower, self._upper)
                if index == 0:
                    position.copy_(initial[start:stop].reshape_as(position))
                velocity.mul_(radius / width)
                if config['max_velocity'] is not None:
                    velocity.clamp_(-config['max_velocity'], config['max_velocity'])
            particle.best_known_position = clone_param_groups(particle.position)
        self.positions = self._population('position')
        self.velocities = self._population('velocity')
        self.personalBestPositions = self.positions.clone()
        self.particleValues = self.personalBestValues = None
        self.bestPosition, self.bestValue = initial.clone(), None
        self.currentValue = self.currentP = None
        self.objectiveVersion = 0
        self.initialState = None
        self.refreshHistory = []

    @torch.no_grad()
    def _step(self):
        """Call native pso.step(), update bestModel, and append one history record.

        First score the N initial particles and seed native memories. Each native
        update then makes N objective calls. Its final closure call returns the
        cached global loss, avoiding a duplicate evaluation. Ties retain memories.
        Leave the live model at the best current particle; bestModel is the
        independent incumbent. step() owns epoch increments and policy calls.

        If evaluation fails, restore native memories, model weights, and RNG;
        publish no history or counters. Objective-side mutations are not undone.
        """
        self._check_parameter_references()
        p_value = self._p_snapshot()
        original, rng_state = self._pack_parameters(), self._generator.get_state()
        # Native step replaces group['params']; preserve the old group dictionaries.
        saved_particles = [([dict(group) for group in particle.position],
                            [dict(group) for group in particle.velocity],
                            particle.best_known_position, particle.best_known_loss_value)
                           for particle in self.pso.particles]
        saved_global = (self.pso.best_known_global_param_groups,
                        self.pso.best_known_global_loss_value)
        try:
            positions, velocities = self._population('position'), self._population('velocity')
            values = self.particleValues
            if values is None:
                values = self._evaluate_positions(positions)
                index = int(values.argmax())
                self._set_native_memories(positions, values, positions[index], float(values[index]))
                before_value = float(values[0])
            else:
                before_value = float(values.max())
            initial_record = self.initialState
            if initial_record is None:
                initial_record = self._make_record(
                    self.epoch, 'initial', positions, velocities, values,
                    self._population('best_known_position'),
                    torch.tensor([-float(p.best_known_loss_value)
                                  for p in self.pso.particles], dtype=torch.float64),
                    self._flatten_groups(self.pso.best_known_global_param_groups),
                    -float(self.pso.best_known_global_loss_value), p_value,
                    objective_before=before_value)
            evaluated = []

            def closure():
                """Score the next moved particle, or return the final cached loss."""
                index = len(evaluated)
                if index == len(self.pso.particles):
                    return self.pso.best_known_global_loss_value
                self._limit_particle(self.pso.particles[index], positions[index])
                value = self._evaluate_model()
                evaluated.append(value)
                return -value

            with self._library_rng():
                self.pso.step(closure)
            positions = self._population('position')
            velocities = self._population('velocity')
            values = torch.tensor(evaluated, dtype=torch.float64)
            personal_positions = self._population('best_known_position')
            personal_values = torch.tensor(
                [-float(p.best_known_loss_value) for p in self.pso.particles], dtype=torch.float64)
            best_position = self._flatten_groups(self.pso.best_known_global_param_groups)
            best_value = -float(self.pso.best_known_global_loss_value)
            best_model = self.bestModel
            if self.bestValue is None or best_value > self.bestValue:
                best_model = self._snapshot_at(best_position)
            record = self._make_record(
                self.epoch + 1, 'update', positions, velocities, values,
                personal_positions, personal_values, best_position, best_value, p_value,
                objective_before=before_value)
            self.model.setParams(positions[record['best_particle']])
        except Exception:
            for particle, saved in zip(self.pso.particles, saved_particles):
                (particle.position, particle.velocity,
                 particle.best_known_position, particle.best_known_loss_value) = saved
            (self.pso.best_known_global_param_groups,
             self.pso.best_known_global_loss_value) = saved_global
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
        positions = self._population('position')
        velocities = self._population('velocity')
        personal_positions = self._population('best_known_position')
        best_position = self._flatten_groups(self.pso.best_known_global_param_groups)
        count = positions.shape[0]
        candidates = torch.cat([positions, personal_positions, best_position[None]])
        scores = self._evaluate_positions(candidates)
        values, personal_values = scores[:count], scores[count:2 * count]
        best_value = float(scores[-1])
        improved = values > personal_values
        personal_positions = torch.where(
            improved.to(self.device)[:, None], positions, personal_positions)
        personal_values = torch.where(improved, values, personal_values)
        index = int(personal_values.argmax())
        if float(personal_values[index]) > best_value:
            best_position = personal_positions[index].clone()
            best_value = float(personal_values[index])
        best_model = self._snapshot_at(best_position)
        record = self._make_record(
            self.epoch, 'refresh', positions, velocities, values,
            personal_positions, personal_values, best_position, best_value, p_value,
            objective_before=float(values.max()), version=self.objectiveVersion + 1)
        try:
            self.model.setParams(positions[record['best_particle']])
        except Exception:
            self.model.setParams(original)
            raise
        self._set_native_memories(personal_positions, personal_values, best_position, best_value)
        self.positions, self.velocities = positions, velocities
        self.particleValues = values
        self.personalBestPositions, self.personalBestValues = personal_positions, personal_values
        self.bestPosition, self.bestValue, self.bestModel = best_position, best_value, best_model
        self.currentValue, self.currentP = record['objective'], p_value
        self.objectiveVersion += 1
        self.refreshHistory.append(record)

    def _limit_particle(self, particle, previous):
        """Apply configured limits to a native move before its objective is scored.

        particle is a native torch_pso Particle. previous is its Torch [D]
        position before the native step. Native position tensors share storage
        with live model parameters during closure.
        The library has already computed velocity; no velocity equation is added
        here. Bound crossings zero only the affected velocity coordinates.
        """
        cap = self.optimConfig['max_velocity']
        for position, velocity, info in zip(
                particle.position[0]['params'], particle.velocity[0]['params'], self.parameterInfo):
            if not torch.isfinite(velocity).all():
                raise FloatingPointError('PSO produced nonfinite velocity.')
            if cap is not None:
                velocity.clamp_(-cap, cap)
                position.copy_(previous[info['start']:info['stop']].reshape_as(position) + velocity)
            if not torch.isfinite(position).all():
                raise FloatingPointError('PSO produced nonfinite positions.')
            outside = (position < self._lower) | (position > self._upper)
            position.clamp_(self._lower, self._upper)
            velocity.masked_fill_(outside, 0)

    @torch.no_grad()
    def _evaluate_positions(self, positions):
        """Score rows using the live model; always restore its original weights.

        Require a callable objective returning a finite real scalar: either a
        zero-dimensional floating Torch tensor or a Python real number (not bool).
        Wrong types/shapes raise TypeError/ValueError; NaN/inf raises
        FloatingPointError. Preserve CI precision as CPU float64 scores.
        """
        original = self._pack_parameters()
        values = []
        try:
            for position in positions:
                self.model.setParams(position)
                values.append(self._evaluate_model())
        finally:
            self.model.setParams(original)
        return torch.tensor(values, dtype=torch.float64)

    def _evaluate_model(self):
        """Return a finite scalar score for the live model, without backward()."""
        if not callable(self.objective):
            raise ValueError('Supply objective(model) before training or refreshing.')
        value = self.objective(self.model)
        if isinstance(value, torch.Tensor):
            if not value.is_floating_point():
                raise TypeError('PSO objective must be a real floating Torch scalar.')
            if value.ndim != 0:
                raise ValueError('PSO objective must be a scalar (zero-dimensional) tensor.')
            value = value.detach()
        elif isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError('PSO objective must return a real scalar or floating Torch scalar.')
        value = float(value)
        if not isfinite(value):
            raise FloatingPointError('PSO objective returned NaN or infinity.')
        return value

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
        variance, mean = torch.var_mean(positions.double(), dim=0, unbiased=False)
        index = int(values.argmax())
        return dict(epoch=epoch, event=event,
                    objective_version=self.objectiveVersion if version is None else version,
                    p=p_value, objective_before=objective_before,
                    objective=float(values[index]), best_objective=best_value,
                    loss=-float(values[index]), best_particle=index,
                    objective_mean=float(values.mean()),
                    objective_std=float(values.std(unbiased=False)),
                    positions=positions, velocities=velocities.detach().cpu().clone(),
                    particle_objectives=values.detach().cpu().clone(),
                    personal_best_positions=personal_positions.detach().cpu().clone(),
                    personal_best_objectives=personal_values.detach().cpu().clone(),
                    best_position=best_position.detach().cpu().clone(),
                    parameter_mean=mean, parameter_variance=variance)

    @contextmanager
    def _library_rng(self):
        """Use the private stream for torch_pso's global-RNG draws, then restore it.

        Only the parameters' CUDA device is included, when applicable. The
        generator advances locally; unrelated global RNG state is preserved.
        """
        cuda = self.device.type == 'cuda'
        with torch.random.fork_rng(devices=[self.device.index] if cuda else []):
            if cuda:
                torch.cuda.set_rng_state(self._generator.get_state(), self.device)
            else:
                torch.set_rng_state(self._generator.get_state())
            try:
                yield
            finally:
                state = torch.cuda.get_rng_state(self.device) if cuda else torch.get_rng_state()
                self._generator.set_state(state)

    @staticmethod
    def _flatten_groups(groups):
        """Copy native parameter groups to one flat vector in getParams() order."""
        return torch.cat([p.detach().reshape(-1) for group in groups for p in group['params']])

    def _population(self, field):
        """Return native position, velocity, or best_known_position as Torch [N,D]."""
        return torch.stack([self._flatten_groups(getattr(p, field)) for p in self.pso.particles])

    def _groups_at(self, position):
        """Split a flat [D] vector into independent native parameter tensors."""
        return [{'params': [position[info['start']:info['stop']].reshape(info['shape']).clone()
                            for info in self.parameterInfo]}]

    def _set_native_memories(self, personal_positions, personal_values, best_position, best_value):
        """Seed or rescore native memories without performing an optimization step.

        Called for initial evaluation and after p/objective changes. Normal
        optimization updates these memories entirely through torch_pso.step().
        Positions are Torch [N,D] and [D]; scores are [N] and a Python float.
        """
        personal_groups = [self._groups_at(position) for position in personal_positions]
        global_groups = self._groups_at(best_position)
        for particle, groups, value in zip(self.pso.particles, personal_groups, personal_values):
            particle.best_known_position = groups
            particle.best_known_loss_value = -float(value)
        self.pso.best_known_global_param_groups = global_groups
        self.pso.best_known_global_loss_value = -best_value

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
            return tuple(float(item.detach()) if isinstance(item, torch.Tensor)
                         else float(item) for item in value)
        return None if value is None else float(value)

    @staticmethod
    def _parameter_layout(model, parameters):
        """Describe getParams() order using tensor names/shapes and flat ranges."""
        names = getattr(model, 'parameterNames', None)
        if names is None:
            module = getattr(model, 'model', model)
            named = ({id(p): name for name, p in module.named_parameters()}
                     if isinstance(module, torch.nn.Module) else {})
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

        Require optimizerType='PSO'. Counts/seeds are Python ints.
        Coefficients, limits, and spreads are finite real numbers, excluding bool;
        coefficients/spreads/speed caps are nonnegative. Bounds are strictly ordered
        with finite width. Type errors raise TypeError; unknown keys/ranges raise
        ValueError. No gradients/backpropagation-through-updates option applies.
        """
        if not isinstance(config, dict):
            raise TypeError('PSO config must be a dictionary.')
        if config.get('optimizerType') != 'PSO':
            raise ValueError("PSO config requires optimizerType='PSO'.")
        unknown = set(config) - cls.DEFAULTS.keys() - {'optimizerType'}
        if unknown:
            raise ValueError(f'Unknown PSO config fields: {", ".join(sorted(unknown))}.')
        result = {'optimizerType': 'PSO', **cls.DEFAULTS, **config}
        count, seed = result['num_particles'], result['seed']
        if type(count) is not int:
            raise TypeError('num_particles must be a Python int.')
        if count < 1:
            raise ValueError('num_particles must be >= 1.')
        if seed is not None:
            if type(seed) is not int:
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
