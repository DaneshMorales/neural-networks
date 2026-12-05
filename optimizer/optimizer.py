"""Training lifecycle shared by all backends; no update algorithm lives here."""
from abc import ABC, abstractmethod
from copy import deepcopy
from math import isfinite
from numbers import Real

import torch

from .continuation_policy import ContinuationSummary


class Optimizer(ABC):
    """Base class for maximizing a scalar objective over a model's parameters.

    State owned by this instance:
        model: Live model passed to the constructor, mutated by the backend.
        optimConfig: Independent copy of the backend's configuration dictionary.
        objective: Callable objective(model); larger values are better.
        bestModel: Independent snapshot of the best candidate at this objective.
            Initially an unevaluated copy; maintained by _step/refreshObjective.
        epoch: Number of completed backend updates. Only step() increments it.
        history: Backend records, documented on each subclass and paired with p.
        continuationPolicy, graphingPolicy: Optional policy objects, shared by
            reference with the caller. Neither is copied or reset here.
        continuationHistory: Short initial/update/p_step summaries for the policy.
        pHistory: Successful p-change logs, including predicted and actual CI.
        pGradientEvaluations: Extra objective calls used for fixed-weight dCI/dp.

    Subclasses own candidate evaluation, best-model selection, history records,
    and any population or cached scores. This class owns iteration and hooks.
    Bee and PSO also reuse the parameter checks/layout helpers below; their
    constructors supply parameters, dtype, device, and parameterInfo.
    """

    def __init__(self, model, optimConfig, *, objective=None,
                 continuationPolicy=None, graphingPolicy=None):
        """Store the live model, copied config, and optional policies.

        Args:
            model: Model exposing its state and live parameter references.
            optimConfig: {optimizerType: "Adam" | "Bee" | "PSO", **kwargs: Any}.
                Backend hyperparameters belong alongside optimizerType; their meanings
                are listed on AdamOptimizer, BeeOptimizer, and PSOOptimizer.
            objective: Optional objective(model) scalar to maximize. No default CI.
                Adam requires a Torch scalar whose backward() computes
                model-parameter gradients.
            continuationPolicy: Optional ContinuationPolicy.checkIf_step(history).
                It returns a p increment; the optimizer applies it and rescores.
            graphingPolicy: Optional object implementing start/afterStep/finish.

        Construction copies optimConfig, keeps the model and policies by reference,
        and does not evaluate the objective. The selected subclass provides backend updates.
        """
        self.model = model
        self.optimConfig = deepcopy(optimConfig)
        self.objective = objective
        self.continuationPolicy = continuationPolicy
        self.graphingPolicy = graphingPolicy
        self.epoch = 0
        self.history = []
        self.bestModel = deepcopy(model)
        self.continuationHistory = []
        self.pHistory = []
        self.pGradientEvaluations = 0

    @abstractmethod
    def _step(self):
        """Perform one backend update at a fixed objective; abstract subclass contract.

        Required cases for each backend implementation:
            First update: evaluate the starting model to initialize incumbent scores.
            Better candidate: copy that model independently into self.bestModel.
            Worse or equal score: retain self.bestModel; a tie is not an improvement.
            Nonfinite objective score: raise FloatingPointError; never publish it as best.
            Objective exception: propagate it; do not append a completed-update record.
            Successful update: append exactly one backend record to self.history.

        Preserve the live model object. Leave its parameters at Adam's current iterate,
        or Bee/PSO's best current population member. Incumbent/population score caches
        belong to the subclass and must refer to the same objective when compared.
        A bestModel snapshot must not alias a candidate that will be mutated later.

        Do not increment epoch or invoke policies; step() owns those actions.
        The pending update index is self.epoch + 1. No automatic rollback of partial
        model/backend mutations occurs if this method raises.

        Returns:
            A backend-defined result, forwarded unchanged by step() and ignored by
            train(). The shared result/record schema is deliberately deferred.
        """
        raise NotImplementedError

    @abstractmethod
    def refreshObjective(self):
        """Rescore retained candidates after an objective change; abstract contract.

        Reevaluate self.model, the saved incumbent, and every retained population or
        personal-best candidate used in comparisons. Reselect bestModel under the new
        objective; old-p and new-p scores must not be compared as equivalent.

        Return None. Do not optimize, increment epoch, append/rewrite training history,
        or invoke policies. Each backend documents its own rescore-failure policy;
        an objective change must be refreshed successfully before training resumes.
        """
        raise NotImplementedError

    def step(self):
        """Run one update, then continuation and graphing; return the backend result.

        Order: _step() -> epoch += 1 -> continuation decision/updateP -> graphing.
        _step owns bestModel selection and the completed-update history record.
        No policy: no continuation checks, gradients, p updates or rescoring.

        Failure cases:
            _step raises: do not increment epoch or run afterStep hooks.
            Continuation raises: skip graphing; the completed update/count remain.
            Graphing raises: the completed update/count remain.
        All exceptions propagate without rollback. Direct step() calls do not invoke
        GraphingPolicy.start/finish; those wrap train() calls only.
        """
        previous = None
        if callable(getattr(self.continuationPolicy, 'checkIf_step', None)):
            previous = (self.epoch, self._scalarP(self.model.problemConfig.get('p')),
                        getattr(self, 'bestValue', None))
        result = self._step()
        self.epoch += 1
        self._runContinuation(previous)
        if self.graphingPolicy is not None:
            self.graphingPolicy.afterStep(self)
        return result

    def _runContinuation(self, previous):
        """Supply small summaries, validate Δp, then apply it before graphing.

        Initial CI comes from the backend's already-scored starting state.
        Policy checks receive an immutable tuple of frozen summaries. Only the
        optimizer appends to these logs. Old afterStep-only hooks remain accepted
        for existing callers; they retain responsibility for their own p changes.
        """
        policy = self.continuationPolicy
        if policy is None:
            return
        if not callable(getattr(policy, 'checkIf_step', None)):
            policy.afterStep(self)
            return
        if not self.continuationHistory:
            epoch, p, ci = previous
            if ci is None:
                initial = getattr(self, 'initialState', None)
                ci = initial['best_objective'] if initial is not None else self.history[-1]['objective_before']
            self.continuationHistory.append(ContinuationSummary(
                epoch, p, ci, event='initial', objective_version=self.objectiveVersion))
        gradient = self.getPGradient() if policy.needs_p_gradient else None
        current = ContinuationSummary(self.epoch, self._scalarP(self.currentP), self.bestValue,
                                      gradient, objective_version=self.objectiveVersion)
        self.continuationHistory.append(current)
        step = policy.checkIf_step(tuple(self.continuationHistory))
        if isinstance(step, bool) or not isinstance(step, Real):
            raise TypeError('checkIf_step(history) must return a real p increment, not a bool or tensor.')
        if not isfinite(step) or step < 0:
            raise ValueError('checkIf_step(history) must return a finite, nonnegative p increment.')
        if step > 0:
            self.updateP(current.p + float(step))

    def updateP(self, p):
        """Set an absolute scalar p, refresh all backend scores, and log the change.

        Call model.updateP(p) when supplied (it must also rebuild cached Kraus
        operators); otherwise assign model.problemConfig['p']. In that case the
        objective must construct its channel from that value on every call, as
        Playground.computeCI does. Never restore old-p incumbent scores.

        A successful change preserves weights/search state, advances the backend's
        objective version, and adds pHistory plus a 'p_step' continuation summary.
        Equal p does nothing. On failure restore p through the same model hook;
        backend refresh failures already preserve cached scores. Exceptions propagate.
        """
        p = self._scalarP(p)
        old_p = self.model.problemConfig['p']
        before_p = self._scalarP(old_p)
        if p == before_p:
            return
        before_ci = getattr(self, 'bestValue', None)
        gradient = None
        if self.continuationHistory:
            latest = self.continuationHistory[-1]
            if latest.epoch == self.epoch and latest.p == before_p:
                gradient = latest.dci_dp
        try:
            self._setModelP(self.model, p)
            self.refreshObjective()
        except Exception:
            self._setModelP(self.model, old_p)
            raise
        after_p = self._scalarP(self.currentP)
        increment = after_p - before_p
        predicted = None if gradient is None or before_ci is None else before_ci + gradient*increment
        self.pHistory.append(dict(epoch=self.epoch, p_before=before_p, p_after=after_p,
                                  p_step=increment, ci_before=before_ci, ci_after=self.bestValue,
                                  dci_dp=gradient, predicted_ci=predicted,
                                  objective_version=self.objectiveVersion))
        self.continuationHistory.append(ContinuationSummary(
            self.epoch, after_p, self.bestValue, event='p_step', objective_version=self.objectiveVersion))

    def getPGradient(self):
        """Return partial dCI/dp at bestModel's fixed weights, using one extra CI call.

        Use an independent, frozen-weight copy and a fresh scalar Torch p. Its
        model.updateP hook, if present, must preserve p's graph while rebuilding
        the channel. The objective must return a finite Torch scalar connected to
        p. Disconnected/nonfinite derivatives raise; a computed zero is valid.
        Do not change live weights, parameter .grad fields, or Adam update graphs.
        This is NOT a derivative through the optimization/training trajectory.
        """
        if getattr(self, 'bestValue', None) is None:
            raise RuntimeError('Evaluate/train the optimizer before requesting dCI/dp.')
        p_value = self._scalarP(self.currentP)
        if self._scalarP(self.model.problemConfig.get('p')) != p_value:
            raise RuntimeError('p changed without refreshObjective(); refresh before requesting dCI/dp.')
        probe = self.getBestModel()
        parameters = list(probe.getParams())
        for parameter in parameters:
            parameter.requires_grad_(False)
        with torch.enable_grad():
            p = torch.tensor(p_value, dtype=torch.float64, device=parameters[0].device, requires_grad=True)
            self._setModelP(probe, p)
            self.pGradientEvaluations += 1
            value = self.objective(probe)
            if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.ndim != 0:
                raise TypeError('dCI/dp requires objective(model) to return a real scalar Torch tensor.')
            if not torch.isfinite(value):
                raise FloatingPointError('CI is nonfinite while computing dCI/dp.')
            if not value.requires_grad:
                raise RuntimeError('CI must keep its Torch graph to p; do not cast/detach p in the channel.')
            gradient, = torch.autograd.grad(value, p, allow_unused=True)
        if gradient is None:
            raise RuntimeError('CI is disconnected from p; rebuild the channel using the supplied Torch p.')
        if not torch.isfinite(gradient):
            raise FloatingPointError('dCI/dp is nonfinite.')
        return float(gradient.detach())

    @staticmethod
    def _setModelP(model, p):
        """Route both live changes and gradient probes through the same channel hook."""
        if callable(getattr(model, 'updateP', None)):
            model.updateP(p)
        else:
            model.problemConfig['p'] = p

    @staticmethod
    def _scalarP(p):
        """Require one finite real p; vector-valued continuation is deferred."""
        if isinstance(p, torch.Tensor):
            if p.ndim != 0 or not p.is_floating_point():
                raise TypeError('Continuation requires a real scalar p.')
            p = float(p.detach())
        if isinstance(p, bool) or not isinstance(p, Real):
            raise TypeError('Continuation requires a real scalar p.')
        if not isfinite(p):
            raise ValueError('Continuation requires a finite p.')
        return float(p)

    def train(self, epochs, showProgress=True):
        """Run additional updates, retaining model/backend state, epoch, and history.

        Args:
            epochs: Nonnegative Python int update count, not a target epoch number.
                Bool, negative, fractional, and string values raise ValueError before
                any policy hook. Zero performs no update but still runs graph hooks.
            showProgress: Truth-tested flag for one tqdm bar; independent of graphing.
                Show cumulative Epoch/target, elapsed/remaining time, CI=currentValue,
                bestCI=bestValue, and p=currentP when available. Scores are cached,
                never reevaluated for display. Missing/unevaluated fields are omitted.

        Returns:
            The live self.history list, not a copy. Repeated calls accumulate records;
            each successful backend update is responsible for its own append.

        Lifecycle and failure cases:
            Start graphing before updates; then call step() epochs times.
            Read progress after continuation/graphing. On exit (also on failure),
            sync the bar to completed epochs, close it, then call graphing.finish.
            Cleanup failures propagate and can mask earlier errors
            or skip remaining cleanup. finish must tolerate partially completed setup.
            See step() for which failures count as completed backend updates.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
            raise ValueError('epochs must be a nonnegative integer.')
        progress = None
        if showProgress:
            from tqdm.auto import tqdm
            progress = tqdm(
                total=self.epoch + epochs, initial=self.epoch,
                desc=f"{self.optimConfig['optimizerType']} Epoch", unit='epoch',
                dynamic_ncols=True, mininterval=0.2,
                bar_format='{desc} {n_fmt}/{total_fmt} |{bar}| [{elapsed}<{remaining}{postfix}]',
            )
        try:
            if self.graphingPolicy is not None:
                self.graphingPolicy.start(self)
            for _ in range(epochs):
                self.step()
                if progress is not None:
                    self._update_progress(progress)
        finally:
            if progress is not None:
                self._update_progress(progress)
                progress.close()
            if self.graphingPolicy is not None:
                self.graphingPolicy.finish(self)
        return self.history

    def _update_progress(self, progress):
        """Publish cached post-policy scores and the actual completed epoch count.

        CI/bestCI label the scalar objective used by this project. Omit None or
        absent fields. Use currentP, not a newly edited config p, to keep scores
        paired with the context in which they were evaluated. Tuple p is shown
        component-wise. No objective evaluation, backward, or per-epoch print.
        refresh=False leaves redraw timing to tqdm; close() flushes final values.
        """
        metrics = {}
        for label, field in [('CI', 'currentValue'), ('bestCI', 'bestValue')]:
            value = getattr(self, field, None)
            if value is not None:
                metrics[label] = f'{value:.8g}'
        p_value = getattr(self, 'currentP', None)
        if p_value is not None:
            metrics['p'] = ('(' + ', '.join(f'{item:.6g}' for item in p_value) + ')'
                            if isinstance(p_value, tuple) else f'{p_value:.6g}')
        progress.set_postfix(metrics, refresh=False)
        progress.update(self.epoch - progress.n)

    def getBestModel(self):
        """Return a deep copy of bestModel without evaluating the objective.

        Mutating the returned model cannot change this optimizer's incumbent.
        Initially the incumbent is the unevaluated starting model. Its selection
        is maintained by the subclass's _step() and refreshObjective() methods.
        """
        return deepcopy(self.bestModel)

    def updateOptimConfig(self, optimConfig):
        """Return a fresh optimizer starting from this optimizer's best model.

        Assign the return value: optimizer = optimizer.updateOptimConfig(config).
        This leaves the current optimizer unchanged. The new instance has fresh
        backend state, epoch zero, empty history, and a copy of the best model.
        optimConfig is a complete replacement dictionary, not a partial patch.

        Objective and policy objects are passed through by reference, including
        any state they hold. They are not reset. The objective must evaluate its
        model argument rather than close over the old optimizer's live model.

        Returns:
            A new backend instance selected by generateOptimizer(). The factory
            raises ValueError for an unsupported optimizerType.
        """
        from .factory import generateOptimizer
        return generateOptimizer(self.getBestModel(), optimConfig, objective=self.objective,
                                 continuationPolicy=self.continuationPolicy,
                                 graphingPolicy=self.graphingPolicy)

    def _pack_parameters(self):
        """Copy the live weights to one flat Torch vector, retaining no graph."""
        return torch.cat([
            parameter.detach().reshape(-1) for parameter in self.parameters
        ])

    def _check_parameter_references(self):
        """Reject external replacement/reordering or shape/dtype/device changes."""
        current = list(self.model.getParams())
        if (
            len(current) != len(self.parameters)
            or any(
                parameter is not expected
                or tuple(parameter.shape) != info['shape']
                or parameter.dtype != self.dtype
                or parameter.device != self.device
                for parameter, expected, info in zip(
                    current, self.parameters, self.parameterInfo
                )
            )
        ):
            raise RuntimeError(
                'Model parameter structure changed; rebuild the optimizer.'
            )

    @staticmethod
    def _parameter_layout(model, parameters):
        """Describe getParams() order using tensor names/shapes and flat ranges."""
        names = getattr(model, 'parameterNames', None)
        if names is None:
            module = getattr(model, 'model', model)
            named = ({id(parameter): name
                      for name, parameter in module.named_parameters()}
                     if isinstance(module, torch.nn.Module) else {})
            names = [named.get(id(parameter), f'parameter_{index}')
                     for index, parameter in enumerate(parameters)]
        if len(names) != len(parameters):
            raise ValueError('parameterNames must match getParams() order and count.')
        layout, start = [], 0
        for name, parameter in zip(names, parameters):
            stop = start + parameter.numel()
            layout.append(dict(name=name, shape=tuple(parameter.shape),
                               start=start, stop=stop))
            start = stop
        return layout

    @staticmethod
    def _validate_parameters(parameters):
        """Require nonempty unique finite real leaf tensors with one dtype/device."""
        if (not parameters
                or len({id(parameter) for parameter in parameters}) != len(parameters)):
            raise ValueError(
                'Bee and PSO require nonempty, unique parameter references.'
            )
        for parameter in parameters:
            if (not isinstance(parameter, torch.Tensor) or not parameter.is_floating_point()
                    or parameter.layout != torch.strided or not parameter.is_leaf):
                raise TypeError('Bee/PSO parameters must be real floating, strided leaf tensors.')
            if parameter.numel() == 0 or not torch.isfinite(parameter).all():
                raise ValueError('Bee/PSO parameter tensors must be nonempty and finite.')
            if parameter.device.type not in ('cpu', 'cuda'):
                raise ValueError('Bee and PSO support CPU and CUDA parameter tensors.')
            if parameter.dtype != parameters[0].dtype or parameter.device != parameters[0].device:
                raise ValueError('Bee/PSO parameters must share dtype and device.')

