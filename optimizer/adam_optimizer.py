"""Maximize a model objective using Adam; no channel or plotting logic."""
from copy import deepcopy

import torch

from .adam_config import validate_adam_config
from .optimizer import Optimizer


class AdamOptimizer(Optimizer):
    """Adam over model.getParams(), maximizing objective(model) directly.

    optimConfig = {
        optimizerType: 'Adam',
        lr: float = 0.001,                 # Update step size; >= 0.
        betas: pair = (0.9, 0.999),         # Moment decay rates; each in [0, 1).
        eps: float = 1e-8,                 # Denominator stability term; >= 0.
        weight_decay: float = 0,           # L2 coefficient; >= 0.
        amsgrad: bool = False,             # Maximum past variance estimate.
        foreach: bool | None = None,       # Group tensor operations.
        capturable: bool = False,          # CUDA graph capture.
        fused: bool | None = None,         # Fused CUDA implementation.
        backprop_through_updates: bool = False,
    }

    Backpropagation through optimizer updates (native: differentiable):
        False -> later backward has no path through Adam to its input gradient g.
        True  -> later CI backward can differentiate with respect to a tracked g.
    True retains CI-gradient history and clones parameters/moments per update;
    it requires model.replaceParams(tensors). No gradient is recomputed by Adam.

    Fields: adam is the native optimizer; parameters are current live tensors;
    bestValue is the incumbent's score (None before evaluation); currentValue/currentP
    cache the scored live objective and its detached p. objectiveVersion
    increments after successful refresh. lastGradients contains the last successful
    update's pre-update gradients (tracked tensors in backprop mode).
    initialState and refreshHistory record scores separately from update history.
    For FF and RBM models, initialState also holds the starting parameters and
    parameterHistory holds each update's gradients and resulting parameters in
    getParams() order as independent CPU tensors.
    """

    def __init__(self, model, optimConfig, *, objective=None,
                 continuationPolicy=None, graphingPolicy=None):
        """Validate config/parameters and construct Adam without evaluating CI.

        Require unique, finite floating/complex leaf tensors from getParams().
        Enable their gradients. Backprop mode also requires replaceParams().
        Config is normalized with defaults; unknown keys/types/ranges fail early.
        maximize is fixed True; False and the old differentiable key are rejected.
        CPU parameters exclude capturable/fused=True. Backprop mode excludes
        foreach/fused=True. Native PyTorch device/dtype restrictions also apply.

        objective=None permits construction/train(0); an actual update requires
        a callable returning a finite real scalar Torch tensor connected to the
        selected parameters. Non-callable objective values raise TypeError.
        """
        config = validate_adam_config(optimConfig)
        parameters = list(model.getParams())
        if not parameters or len({id(p) for p in parameters}) != len(parameters):
            raise ValueError('getParams() must supply a nonempty, unique parameter list.')
        if any(not isinstance(p, torch.Tensor) or not (p.is_floating_point() or p.is_complex())
               or not p.is_leaf for p in parameters):
            raise TypeError('Initial parameters must be floating/complex leaf tensors.')
        if any(not torch.isfinite(p).all() for p in parameters):
            raise FloatingPointError('Initial parameters must be finite.')
        if config['backprop_through_updates'] and not callable(getattr(model, 'replaceParams', None)):
            raise TypeError('Backpropagation through updates requires model.replaceParams(tensors).')
        if config['capturable'] or config['fused']:
            if not all(p.is_cuda and p.is_floating_point() for p in parameters):
                raise ValueError('capturable/fused=True requires real floating CUDA parameters.')
        if objective is not None and not callable(objective):
            raise TypeError('objective must be callable or None.')
        for parameter in parameters:
            parameter.requires_grad_(True)
        super().__init__(model, config, objective=objective,
                         continuationPolicy=continuationPolicy, graphingPolicy=graphingPolicy)
        self.parameters = parameters
        self.backpropThroughUpdates = config['backprop_through_updates']
        kwargs = {key: value for key, value in config.items()
                  if key not in ('optimizerType', 'backprop_through_updates')}
        self.adam = torch.optim.Adam(parameters, differentiable=self.backpropThroughUpdates, **kwargs)
        self.bestValue = None
        self.currentValue = None
        self.currentP = None
        self.objectiveVersion = 0
        self.lastGradients = None
        self.initialState = None
        self.refreshHistory = []
        self.parameterHistory = []

    def _step(self):
        """Evaluate -> backward -> Adam update -> evaluate; return the history record.

        First update: current weights initialize the evaluated incumbent.
        Better pre/post-update value: save an independent, graph-free snapshot.
        Equal/worse value: keep the incumbent. Never rewind the live iterate.
        Unused parameters: skip them; all unused/detached objective: RuntimeError.
        Invalid score/gradient/updated parameter: FloatingPointError.

        Append one record only after the whole update succeeds: epoch,
        objective_version, p, objective_before, objective, best_objective, loss=-objective.
        p is captured before continuation; tensors become scalar/tuple metadata.
        step() owns epoch increments and policy hooks. Errors propagate without
        rollback; after an update/post-evaluation failure native state may have
        advanced. Recover from getBestModel()/updateOptimConfig when needed.
        """
        self._check_parameter_references()
        p_value = self._p_snapshot()
        self.adam.zero_grad(set_to_none=True)
        before = self._evaluate(self.model, with_grad=True)
        if not before.requires_grad:
            raise RuntimeError('objective must retain its Torch graph to the model parameters.')
        before_value = float(before.detach())
        best_model, best_value = self.bestModel, self.bestValue
        if best_value is None or before_value > best_value:
            best_model, best_value = self._snapshot(self.model), before_value

        save_parameters = getattr(self.model, 'problemConfig', {}).get('modelType') in ('FF', 'RBM')
        initial = self.initialState
        if initial is None:
            initial = dict(epoch=self.epoch, event='initial', objective_version=self.objectiveVersion,
                           p=p_value, objective_before=before_value, objective=before_value,
                           best_objective=best_value, loss=-before_value)
            if save_parameters:
                initial['parameters'] = [p.detach().to('cpu', copy=True) for p in self.parameters]
        gradients = self._gradients(before)
        if save_parameters:
            path = dict(epoch=self.epoch + 1, objective_version=self.objectiveVersion, p=p_value,
                        gradients=[None if g is None else g.detach().to('cpu', copy=True)
                                   for g in gradients])
        if self.backpropThroughUpdates:
            updated = self._step_with_backprop(gradients)
            self.model.replaceParams(updated)
            self.parameters = updated
            self._check_parameter_references()
        else:
            self.adam.step()
        if any(not torch.isfinite(p).all() for p in self.parameters):
            raise FloatingPointError('Adam produced nonfinite parameters.')
        after_value = float(self._evaluate(self.model))
        if after_value > best_value:
            best_model, best_value = self._snapshot(self.model), after_value
        if save_parameters:
            path['parameters'] = [p.detach().to('cpu', copy=True) for p in self.parameters]
            self.parameterHistory.append(path)
        self.initialState = initial
        self.bestModel, self.bestValue = best_model, best_value
        self.currentValue, self.currentP = after_value, p_value
        self.lastGradients = gradients
        record = dict(epoch=self.epoch + 1, objective_version=self.objectiveVersion,
                      objective_before=before_value, objective=after_value,
                      best_objective=best_value, loss=-after_value, p=p_value)
        self.history.append(record)
        return record

    def refreshObjective(self):
        """Rescore current/incumbent weights in the CURRENT model's problem context.

        Preserve live parameters and Adam moments, epoch, and earlier records.
        Copy the current model's config/buffers before loading incumbent weights,
        so a saved old p is not accidentally used. Strictly better current score
        wins; ties keep incumbent weights. Commit bestValue/bestModel and
        currentValue/currentP, then advance objectiveVersion, only after both
        finite evaluations succeed. On failure
        leave those fields unchanged; fix/restore the objective and refresh again
        before continuing. No backward, native step, or policy hook is called.
        """
        self._check_parameter_references()
        p_value = self._p_snapshot()
        candidate = self._snapshot(self.model)
        with torch.no_grad():
            for destination, source in zip(candidate.getParams(), self.bestModel.getParams()):
                destination.copy_(source)
        current_value = float(self._evaluate(self.model))
        incumbent_value = float(self._evaluate(candidate))
        if current_value > incumbent_value:
            candidate, incumbent_value = self._snapshot(self.model), current_value
        self.bestModel, self.bestValue = candidate, incumbent_value
        self.currentValue, self.currentP = current_value, p_value
        self.objectiveVersion += 1
        self.refreshHistory.append(dict(
            epoch=self.epoch, event='refresh', objective_version=self.objectiveVersion, p=p_value,
            objective_before=current_value, objective=current_value, best_objective=incumbent_value,
            loss=-current_value))

    def _p_snapshot(self):
        """Copy p from the model's problem config into scalar/tuple metadata.

        None means p is not supplied. Detach tensors so logging never retains
        their graph. Capture before training/refresh, before continuation hooks
        can change p. The objective must actually use this config value for p.
        """
        value = getattr(self.model, 'problemConfig', {}).get('p')
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            return float(value) if value.ndim == 0 else tuple(value.reshape(-1).tolist())
        if isinstance(value, (tuple, list)):
            return tuple(float(v.detach()) if isinstance(v, torch.Tensor) else float(v) for v in value)
        return None if value is None else float(value)

    def detachUpdateGraph(self):
        """Start a new backpropagation window, retaining weights and Adam moment values.

        After a later backward consumes a rollout's graph, call this before
        further tracked training. Replace tensors with independent leaves and
        detach moment history; lastGradients becomes None. Epoch, history,
        objectiveVersion, and bestModel/score stay unchanged. Normal mode: no-op.
        """
        if self.backpropThroughUpdates:
            self._check_parameter_references()
            updated = [p.detach().clone().requires_grad_(True) for p in self.parameters]
            self._move_adam_state(updated, detach=True)
            self.parameters = updated
            self.model.replaceParams(self.parameters)
            self._check_parameter_references()
            self.lastGradients = None

    def _check_parameter_references(self):
        """Reject external replacement/reordering; Adam must optimize the model's live tensors."""
        current = list(self.model.getParams())
        if (len(current) != len(self.parameters)
                or any(a is not b for a, b in zip(current, self.parameters))):
            raise RuntimeError('Model parameter references changed; rebuild AdamOptimizer.')

    def _evaluate(self, model, with_grad=False):
        """Evaluate objective(model); require a finite, real, zero-dimensional tensor.

        Training enables autograd; score-only evaluations disable it. Missing
        objective raises ValueError, wrong output type/shape TypeError/ValueError,
        and NaN/inf FloatingPointError. Objective exceptions propagate unchanged.
        """
        if not callable(self.objective):
            raise ValueError('Supply objective(model) before training or refreshing.')
        with torch.enable_grad() if with_grad else torch.no_grad():
            value = self.objective(model)
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise TypeError('objective must return a real floating Torch tensor.')
        if value.ndim != 0:
            raise ValueError('objective must return a scalar (zero-dimensional) tensor.')
        if not torch.isfinite(value):
            raise FloatingPointError('objective returned NaN or infinity.')
        return value

    def _gradients(self, value):
        """Compute selected-parameter gradients; retain their history only in backprop mode.

        Normal mode uses backward(inputs=parameters), leaving external leaf .grad
        fields untouched. Backprop mode retains each returned gradient for a later
        backward. None means an unused parameter; reject all-unused, sparse, or
        nonfinite gradients before the native update.
        """
        if self.backpropThroughUpdates:
            gradients = torch.autograd.grad(value, self.parameters, create_graph=True, allow_unused=True)
            for gradient in gradients:
                if gradient is not None:
                    # Even a constant CI gradient can be an input to a later
                    # derivative of Adam's update, without a preceding CI path.
                    gradient.requires_grad_(True)
                    gradient.retain_grad()
        else:
            value.backward(inputs=self.parameters)
            gradients = tuple(p.grad for p in self.parameters)
        if all(gradient is None for gradient in gradients):
            raise RuntimeError('objective does not depend on any selected model parameter.')
        for gradient in gradients:
            if gradient is not None:
                if gradient.is_sparse:
                    raise RuntimeError('AdamOptimizer does not support sparse gradients.')
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError('objective produced nonfinite parameter gradients.')
        return gradients

    @torch.enable_grad()
    def _step_with_backprop(self, gradients):
        """Run Adam on graph-preserving copies; return updated tensor references.

        Clone parameters and moment/step tensors before native in-place updates,
        so a later backward can still use earlier versions. Attach the existing
        gradients; native Adam does not reevaluate CI. _step installs the returned
        tensors in the model. Errors propagate without rollback.
        """
        updated = [parameter.clone() for parameter in self.parameters]
        for new, gradient in zip(updated, gradients):
            new.retain_grad()
            new.grad = gradient
        self._move_adam_state(updated)
        self.adam.step()
        return updated

    def _move_adam_state(self, updated, detach=False):
        """Rekey Adam's single parameter group and clone its moment tensors.

        Keep each moment's graph for a tracked update. detach=True retains only
        values when detachUpdateGraph starts a new backpropagation window.
        self.parameters still contains the old references while this runs.
        """
        for old, new in zip(self.parameters, updated):
            old_state = self.adam.state.pop(old, {})
            self.adam.state[new] = {
                name: (value.detach().clone() if detach else value.clone())
                if isinstance(value, torch.Tensor) else value
                for name, value in old_state.items()
            }
        self.adam.param_groups[0]['params'] = updated

    @staticmethod
    def _snapshot(model):
        """Deep-copy model with independent leaf parameters, excluding update graphs.

        The memo preserves aliases between getParams() and registered network
        parameters. Non-leaf tracked tensors cannot be deep-copied directly.
        """
        memo = {id(p): torch.nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad)
                for p in model.getParams()}
        return deepcopy(model, memo)
