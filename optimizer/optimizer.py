"""Training lifecycle shared by all backends; no update algorithm lives here."""
from abc import ABC, abstractmethod
from copy import deepcopy


class Optimizer(ABC):
    """Base class for maximizing a scalar objective over a model's parameters.

    State owned by this instance:
        model: Live model passed to the constructor, mutated by the backend.
        optimConfig: Independent copy of the backend's configuration dictionary.
        objective: Callable objective(model); larger values are better.
        bestModel: Independent snapshot of the best candidate at this objective.
            Initially an unevaluated copy; maintained by _step/refreshObjective.
        epoch: Number of completed backend updates. Only step() increments it.
        history: List of records appended by the backend. Its schema is pending.
        continuationPolicy, graphingPolicy: Optional policy objects, shared by
            reference with the caller. Neither is copied or reset here.

    Subclasses own candidate evaluation, best-model selection, history records,
    and any population or cached scores. This class owns iteration and hooks.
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
            continuationPolicy: Optional object implementing afterStep(optimizer).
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

        Order: _step() -> epoch += 1 -> continuation.afterStep -> graphing.afterStep.
        _step owns bestModel selection and the completed-update history record.

        Failure cases:
            _step raises: do not increment epoch or run afterStep hooks.
            Continuation raises: skip graphing; the completed update/count remain.
            Graphing raises: the completed update/count remain.
        All exceptions propagate without rollback. Direct step() calls do not invoke
        GraphingPolicy.start/finish; those wrap train() calls only.
        """
        result = self._step()
        self.epoch += 1
        if self.continuationPolicy is not None:
            self.continuationPolicy.afterStep(self)
        if self.graphingPolicy is not None:
            self.graphingPolicy.afterStep(self)
        return result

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
