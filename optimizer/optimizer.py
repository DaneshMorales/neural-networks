"""Training lifecycle shared by all backends; no update algorithm lives here."""
import csv
import json
import os
import re
from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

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
    """

    default_results_dir = Path(__file__).resolve().parents[1] / 'training_results'
    run_directory_layout = 2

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
        self.training_id = uuid4().hex
        self._run_folders = {}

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

    def train(self, epochs, showProgress=True, *, target=None, results_dir=None):
        """Run additional updates, retaining model/backend state, epoch, and history.

        Args:
            epochs: Nonnegative Python int update count, not a target epoch number.
                Bool, negative, fractional, and string values raise ValueError before
                any policy hook. Zero performs no update but still runs graph hooks.
            showProgress: Truth-tested flag for one tqdm bar; independent of graphing.
                Show cumulative Epoch/target, elapsed/remaining time, CI=currentValue,
                bestCI=bestValue, and p=currentP when available. Scores are cached,
                never reevaluated for display. Missing/unevaluated fields are omitted.
            target: Optional benchmark in the objective's units at the final noise
                setting. Reaching or exceeding target - 1e-7 counts as a hit.
                Defaults to problemConfig['target'] when supplied.
            results_dir: Output directory for FF and RBM models. Defaults to
                training_results beside the project's optimizer directory. Each
                completed nonempty call publishes one cumulative snapshot. Calls
                on the same optimizer share a training_id. Results are grouped
                by channel/noise/optimizer, network architecture, then seed and
                repeat. An epoch folder holds each cumulative snapshot.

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
        config = getattr(self.model, 'problemConfig', {})
        save_run = epochs > 0 and config.get('modelType') in ('FF', 'RBM')
        if save_run:
            root = Path(results_dir) if results_dir is not None else self.default_results_dir
            root.mkdir(parents=True, exist_ok=True)
            target = config.get('target') if target is None else target
            if target is not None:
                target = float(target)
                if not isfinite(target):
                    raise ValueError('The training target must be finite.')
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
        if not save_run:
            return self.history

        best = self.bestModel
        config = best.problemConfig
        spec = config['modelSpec']
        model_config = dict(config)
        channel = config.get('kraus_at_p')
        if channel is not None:
            model_config['kraus_at_p'] = getattr(channel, '__qualname__', type(channel).__name__)
        backend = self.optimConfig['optimizerType']
        model_seed = spec.get('seed') if isinstance(spec, dict) else None
        if config['modelType'] == 'FF':
            layers = list(best.model)
            widths = [layer.out_features for layer in layers[:-1:2]]
            activations = [type(layer).__name__ for layer in layers[1::2]]
            output_width = layers[-1].out_features
            model_config['modelSpec'] = dict(spec) if isinstance(spec, dict) else {}
            model_config['modelSpec'].update(hidden_layers=list(zip(widths, activations)), readout=best.model.readout)
        else:
            widths, activations, output_width = [spec['nh']], [], None

        # A refresh at the same epoch starts a new scoring context.
        events = [self.initialState, *self.history, *self.refreshHistory]
        events.sort(key=itemgetter('epoch', 'objective_version'))
        stage = [event for event in events if event['objective_version'] == self.objectiveVersion]
        best_epoch = next(event['epoch'] for event in stage if event['best_objective'] == self.bestValue)
        tolerance = 1e-7
        first_hit = next((event['epoch'] for event in stage
                          if target is not None and event['best_objective'] >= target - tolerance), None)
        run_id = f'{backend}-{self.training_id}-e{self.epoch}'
        channel_name = config.get('channelType') or model_config.get('kraus_at_p') or 'channel'
        experiment = f"{channel_name}-{config['n']}-{backend}-ref{config['m']}"
        if self.currentP is not None:
            noise = self.currentP if isinstance(self.currentP, tuple) else (self.currentP,)
            experiment += '-p' + '_'.join(map(str, noise))
        if (config.get('dA', 2), config.get('dR', 2)) != (2, 2):
            experiment += f"-dA{config.get('dA', 2)}-dR{config.get('dR', 2)}"
        readout = getattr(best.model, 'readout', type(best.model).__name__)
        architecture = '-'.join([
            config['modelType'], 'x'.join(map(str, widths)) or 'linear', *activations,
            config.get('basisType', 'raw'), config['encoding'], readout,
        ])
        group = Path(*(re.sub(r'[^A-Za-z0-9._-]+', '-', part)[:180].strip('._-') or 'unspecified'
                       for part in (experiment, architecture)))
        optimizer_seed = getattr(self, 'seed', None)
        seed = model_seed if model_seed is not None else optimizer_seed
        seed_label = f'seed-{int(seed):03d}' if seed is not None else 'seed-unspecified'
        if model_seed is not None and optimizer_seed is not None and model_seed != optimizer_seed:
            seed_label = f'model-{seed_label}-optimizer-seed-{int(optimizer_seed):03d}'

        # Reserving a repeat with mkdir keeps simultaneous runs of one seed distinct.
        key = ((root / group).resolve(), seed_label)
        if key not in self._run_folders:
            (root / group).mkdir(parents=True, exist_ok=True)
            repeat = 1
            while True:
                folder = group / f'{seed_label}-run-{repeat:02d}'
                try:
                    (root / folder).mkdir()
                except FileExistsError:
                    repeat += 1
                    continue
                self._run_folders[key] = folder
                break
        run_path = self._run_folders[key] / f'epoch-{self.epoch}'
        history_path = run_path / 'history.csv'
        candidates_path = run_path / 'candidates.csv'
        checkpoint_path = run_path / 'checkpoint.pt'
        objective_name = getattr(self.objective, '__qualname__', type(self.objective).__name__)
        units = config.get('objective_units', '')
        if (getattr(self.objective, '__module__', '') == 'utils.entropies' and objective_name == 'ci_rate'):
            units = 'bits/use'
        summary = dict(
            run_id=run_id, training_id=self.training_id, finished_utc=datetime.now(timezone.utc).isoformat(),
            model_type=config['modelType'], model_seed=model_seed, optimizer=backend,
            optimizer_seed=optimizer_seed, optimizer_config=json.dumps(self.optimConfig),
            channel=config.get('channelType'), p=self.currentP,
            kraus_function=model_config.get('kraus_at_p'), n=config['n'], m=config['m'],
            system_dimension=config.get('dA', 2), reference_dimension=config.get('dR', 2),
            basis=config.get('basisType', 'raw'), encoding=config['encoding'], input_width=best.nv,
            hidden_layers=len(widths), hidden_widths=json.dumps(widths), activations=json.dumps(activations),
            readout=readout, output_width=output_width,
            parameter_count=best.num_parameters, model_config=json.dumps(model_config, default=str),
            objective=objective_name, objective_units=units, start_epoch=self.epoch - epochs,
            completed_epochs=self.epoch, objective_version=self.objectiveVersion,
            final_objective=self.currentValue, best_objective=self.bestValue, best_epoch=best_epoch,
            best_rate_bits_per_use=self.bestValue if units == 'bits/use' else None,
            best_information_bits=self.bestValue * config['n'] if units == 'bits/use' else None,
            target=target, target_tolerance=tolerance, first_target_epoch=first_hit,
            reached_target=(first_hit is not None) if target is not None else None,
            within_target_tolerance=abs(self.bestValue - target) <= tolerance if target is not None else None,
            history_path=history_path.as_posix(), candidates_path=candidates_path.as_posix(),
            checkpoint_path=checkpoint_path.as_posix(),
        )
        # Publish the complete run directory before indexing it in the shared CSV.
        with TemporaryDirectory(dir=root, prefix='.writing-') as tmp:
            staging = Path(tmp)
            with (staging / history_path.name).open('w', newline='', encoding='utf-8') as stream:
                columns = ('epoch', 'event', 'objective_version', 'p', 'objective_before', 'objective',
                           'best_objective', 'loss', 'objective_mean', 'objective_std', 'best_particle',
                           'best_site', 'objective_evaluations', 'total_evaluations')
                writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
                writer.writeheader()
                for event in events:
                    writer.writerow({'event': 'update', **event})
            with (staging / candidates_path.name).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(('epoch', 'event', 'objective_version', 'p', 'kind', 'candidate_id',
                                 'parent_id', 'objective', 'personal_best_objective'))
                for event in events:
                    prefix = (event['epoch'], event.get('event', 'update'), event['objective_version'], event['p'])
                    if backend == 'PSO':
                        for i, (score, personal) in enumerate(zip(event['particle_objectives'].tolist(),
                                                                  event['personal_best_objectives'].tolist())):
                            writer.writerow((*prefix, 'particle', i, None, score, personal))
                    elif backend == 'Bee':
                        trials = event['evaluations']
                        for kind, site, parent, score in zip(trials['kinds'], trials['site_ids'].tolist(),
                                                             trials['parent_site_ids'].tolist(), trials['objectives'].tolist()):
                            writer.writerow((*prefix, kind, site, parent, score, None))
                    else:
                        writer.writerow((*prefix, 'iterate', 0, None, event['objective'], None))
            with torch.no_grad():
                torch.save(dict(
                    summary=summary, best_state=best.getState().detach().cpu(), labels=best.labels.detach().cpu(),
                    best_parameters={name: p.detach().cpu() for name, p in zip(best.parameterNames, best.getParams())},
                    initial_state=self.initialState, history=self.history, refresh_history=self.refreshHistory,
                    parameter_history=getattr(self, 'parameterHistory', []), p_history=self.pHistory,
                    continuation_history=[vars(item) for item in self.continuationHistory],
                ), staging / checkpoint_path.name)
            with (staging / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=summary)
                writer.writeheader()
                writer.writerow(summary)
            staging.rename(root / run_path)

        with (root / 'runs.csv').open('a+', newline='', encoding='utf-8') as stream:
            # Serialize concurrent writers, including creation of the first header.
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0, os.SEEK_END)
            writer = csv.DictWriter(stream, fieldnames=summary)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(summary)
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
