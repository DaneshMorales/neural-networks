"""Adaptive, measured-CI continuation for CITrainer.

The controller checks a rolling window of best-CI gains at ONE fixed p. If the
gain exceeds min_gain, it spends ci_drop (or a fraction of that gain) on a p
increase. The first estimate is delta_p = safety_factor * drop / (-dCI_dp).
Every proposed p is evaluated at the SAME best weights before committing; an
oversized drop is backtracked. CITrainer.update_p then rebuilds Kraus operators
and rescores optimizer memories. Both rejected and accepted decisions are saved.

An optional plateau_patience enables a separately labeled plateau trigger.
It is disabled by default: a strict gain-only policy can stop progressing once
the current-p solution converges.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ContinuationConfig:
    """All CI quantities are TOTAL CI in bits, independent of plot scaling.

    window: Number of optimizer steps over which best-CI gain is measured.
    min_gain: Minimum gain in that window that triggers a move.
    ci_drop: Positive fixed drop, or 'gain' to use drop_fraction * window_gain.
    drop_fraction: Fraction of window gain to spend when ci_drop='gain'.
    ci_floor: Lowest allowed fixed-weight CI after increasing p.
    p_max: Continuation target; None uses the channel's upper p bound.
    max_p_step/min_p_step: Bounds on an individual p increase.
    safety_factor: Conservative multiplier on the derivative-based estimate.
    max_backtracks/backtrack_factor: Maximum retries and step shrink factor.
    min_abs_slope: Skip a flat/nonnegative dCI/dp instead of dividing by zero.
    gradient_method/gradient_epsilon: CITrainer.p_gradient options.
    cooldown: Minimum steps per p segment; window must also be filled.
    warmup_steps: Initial optimizer steps during which p remains fixed. This
        applies once after configuring the controller, not after every p change.
    plateau_patience: Optional steps without a min_gain improvement; None off.
    plateau_ci_drop: Fixed drop for this optional trigger, not the gain trigger.
    plateau_drop_fraction: Optional fraction of current best CI used instead
        of plateau_ci_drop; useful when starting p changes the CI scale.
    reset_optimizer: False preserves patches/velocities/moments across p moves.
    tolerance: Absolute numerical tolerance for the measured CI-drop checks.
    """
    window: int = 20
    min_gain: float = 1e-5
    ci_drop: float | str = 'gain'
    drop_fraction: float = 1.
    ci_floor: float = 1e-5
    p_max: float | None = None
    max_p_step: float = 1e-4
    min_p_step: float = 1e-9
    safety_factor: float = .9
    max_backtracks: int = 12
    backtrack_factor: float = .5
    min_abs_slope: float = 1e-8
    gradient_method: str = 'auto'
    gradient_epsilon: float = 1e-6
    cooldown: int = 0
    warmup_steps: int = 0
    plateau_patience: int | None = None
    plateau_ci_drop: float = 5e-4
    plateau_drop_fraction: float | None = None
    reset_optimizer: bool = False
    tolerance: float = 1e-10

    def __post_init__(self):
        for name, minimum in (('window', 1), ('cooldown', 0), ('warmup_steps', 0), ('max_backtracks', 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}.')
        if self.plateau_patience is not None:
            if isinstance(self.plateau_patience, bool) or not isinstance(self.plateau_patience, int) or self.plateau_patience < 1:
                raise ValueError('plateau_patience must be a positive integer or None.')
        if self.plateau_drop_fraction is not None:
            if (isinstance(self.plateau_drop_fraction, bool)
                    or not math.isfinite(self.plateau_drop_fraction)
                    or not 0 < self.plateau_drop_fraction <= 1):
                raise ValueError('plateau_drop_fraction must be in (0,1] or None.')
        for name in ('min_gain', 'drop_fraction', 'max_p_step', 'min_p_step',
                     'min_abs_slope', 'gradient_epsilon', 'plateau_ci_drop'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite.')
        for name in ('ci_floor', 'tolerance'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be nonnegative and finite.')
        if self.ci_drop != 'gain':
            if isinstance(self.ci_drop, (bool, str)) or not math.isfinite(self.ci_drop) or self.ci_drop <= 0:
                raise ValueError("ci_drop must be a positive number or 'gain'.")
        if not 0 < self.safety_factor <= 1 or not 0 < self.backtrack_factor < 1:
            raise ValueError('safety_factor must be in (0,1]; backtrack_factor in (0,1).')
        if self.min_p_step > self.max_p_step:
            raise ValueError('min_p_step cannot exceed max_p_step.')
        if self.p_max is not None and (isinstance(self.p_max, bool) or not math.isfinite(self.p_max)):
            raise ValueError('p_max must be finite or None.')
        if self.gradient_method not in {'auto', 'autograd', 'finite_difference'}:
            raise ValueError('Invalid gradient_method.')
        if not isinstance(self.reset_optimizer, bool):
            raise ValueError('reset_optimizer must be a boolean.')


class CIContinuation:
    """Attached by trainer.configure_continuation(config); train/step use it."""

    def __init__(self, trainer, config):
        self.trainer = trainer
        self.config = config if isinstance(config, ContinuationConfig) else ContinuationConfig(**dict(config))
        if self.config.p_max is None:
            if trainer.p_bounds is None:
                raise ValueError('Set p_max for a channel without p_bounds.')
            self.p_max = float(trainer.p_bounds[1])
        else:
            self.p_max = trainer._check_p(self.config.p_max)
        if self.p_max < trainer.p:
            raise ValueError('p_max cannot be below the current p.')
        self.configured_epoch = trainer.epoch
        self.on_p_update(trainer.history[-1])

    def on_p_update(self, record):
        self.segment = record['segment']
        self.start_epoch = record['epoch']
        self.points = deque([(record['epoch'], record['best_ci'])], maxlen=self.config.window + 1)
        self.last_gain_epoch = record['epoch']
        self.gain_anchor = record['best_ci']

    def _finish(self, source, decision):
        decision['evaluations_after_decision'] = self.trainer.evaluation_count
        decision['decision_index'] = len(self.trainer.continuation_history)
        self.trainer.continuation_history.append(deepcopy(decision))
        source['continuation'] = deepcopy(decision)
        if decision['status'] in {'updated', 'update_failed'}:
            self.trainer.history[-1]['continuation'] = deepcopy(decision)
        self.trainer.events.append({'event': 'continuation_decision', **deepcopy(decision)})
        return decision

    def after_step(self, record):
        c, t = self.config, self.trainer
        if record['segment'] != self.segment:
            self.on_p_update(record)
        elif self.points[-1][0] != record['epoch']:
            self.points.append((record['epoch'], record['best_ci']))
        if record['best_ci'] - self.gain_anchor >= c.min_gain:
            self.last_gain_epoch, self.gain_anchor = record['epoch'], record['best_ci']
        full = len(self.points) == c.window + 1
        gain = record['best_ci'] - self.points[0][1] if full else None
        d = {'epoch': record['epoch'], 'segment': record['segment'], 'p_before': record['p'],
             'p_after': record['p'], 'window': c.window, 'window_start_epoch': self.points[0][0],
             'window_gain': gain, 'min_gain': c.min_gain, 'ci_before': record['best_ci'],
             'warmup_steps': c.warmup_steps, 'warmup_elapsed': record['epoch'] - self.configured_epoch,
             'source_history_index': len(t.history) - 1, 'evaluations_before_decision': t.evaluation_count,
             'status': 'waiting', 'trigger': None, 'reason': None, 'probes': []}
        if t.p >= self.p_max:
            d.update(status='at_target', reason='p_max_reached')
            return self._finish(record, d)
        if record['epoch'] - self.configured_epoch < c.warmup_steps:
            d['reason'] = 'initial_warmup'
            return self._finish(record, d)
        if not full or record['epoch'] - self.start_epoch < c.cooldown:
            d['reason'] = 'window_or_cooldown'
            return self._finish(record, d)
        if gain >= c.min_gain:
            d['trigger'] = 'gain'
            requested = gain * c.drop_fraction if c.ci_drop == 'gain' else float(c.ci_drop)
        elif (c.plateau_patience is not None
              and record['epoch'] - self.last_gain_epoch >= c.plateau_patience):
            d['trigger'] = 'plateau'
            requested = (record['best_ci'] * c.plateau_drop_fraction
                         if c.plateau_drop_fraction is not None else c.plateau_ci_drop)
        else:
            d['reason'] = 'gain_below_threshold'
            return self._finish(record, d)
        budget = max(0., min(requested, record['best_ci'] - c.ci_floor))
        d.update(requested_ci_drop=requested, allowed_ci_drop=budget,
                 ci_floor=c.ci_floor, drop_anchor='best_parameters_fixed')
        if budget <= c.tolerance:
            d.update(status='skipped', reason='insufficient_ci_above_floor')
            return self._finish(record, d)
        anchor = t._best_parameters.copy()
        derivative = t.p_gradient(c.gradient_method, epsilon=c.gradient_epsilon, parameters=anchor)
        d['p_gradient'] = deepcopy(derivative)
        slope = derivative.get('dCI_dp')
        if derivative['status'] != 'ok' or slope is None or not math.isfinite(slope):
            d.update(status='skipped', reason='gradient_unavailable')
            return self._finish(record, d)
        if slope >= -c.min_abs_slope:
            d.update(status='skipped', reason='slope_not_sufficiently_negative')
            return self._finish(record, d)
        initial_step = c.safety_factor * budget / (-slope)
        step = min(initial_step, c.max_p_step, self.p_max - t.p)
        d.update(unclipped_p_step=initial_step, proposed_p_step=step)
        accepted = None
        for attempt in range(c.max_backtracks + 1):
            if step < c.min_p_step or t.p + step <= t.p:
                d['reason'] = 'p_step_below_minimum'
                break
            proposal = min(t.p + step, self.p_max)
            probe = {'attempt': attempt, 'p': proposal, 'p_step': proposal - t.p}
            try:
                ci = t.evaluate_p(proposal, parameters=anchor)
                drop = record['best_ci'] - ci
                ok = ci >= c.ci_floor - c.tolerance and drop <= budget + c.tolerance
                probe.update(ci=ci, actual_ci_drop=drop, accepted=ok,
                             reason='accepted' if ok else 'drop_or_floor_exceeded')
                if ok:
                    accepted = probe
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                probe.update(accepted=False, reason='probe_error', error=f'{type(exc).__name__}: {exc}')
            d['probes'].append(probe)
            if accepted is not None:
                break
            step *= c.backtrack_factor
        if accepted is None:
            d.update(status='rejected', reason=d['reason'] or 'backtracking_exhausted')
            return self._finish(record, d)
        d.update(anchor_parameters=anchor, accepted_p_step=accepted['p_step'],
                 predicted_ci_drop=-slope * accepted['p_step'], actual_ci_drop=accepted['actual_ci_drop'],
                 anchor_ci_after=accepted['ci'], p_after=accepted['p'],
                 backtracks=len(d['probes']) - 1, optimizer_action='reset' if c.reset_optimizer else 'rescore')
        try:
            t.update_p(accepted['p'], reset_optimizer=c.reset_optimizer)
        except BaseException as exc:
            d.update(status='update_failed', reason=f'{type(exc).__name__}: {exc}', p_after=t.p)
            self._finish(record, d)
            raise
        d.update(status='updated', reason='accepted', best_ci_after=t._best_ci,
                 current_ci_after=t.history[-1]['ci'], new_segment=t.segment,
                 new_history_index=len(t.history) - 1)
        return self._finish(record, d)

    def result(self):
        history = self.trainer.continuation_history
        updates = [d for d in history if d['status'] == 'updated']
        return {'config': asdict(self.config), 'resolved_p_max': self.p_max,
                'decisions': deepcopy(history), 'updates': deepcopy(updates),
                'summary': {'decisions': len(history), 'p_updates': len(updates),
                            'gain_updates': sum(d['trigger'] == 'gain' for d in updates),
                            'plateau_updates': sum(d['trigger'] == 'plateau' for d in updates),
                            'initial_p': history[0]['p_before'] if history else self.trainer.p,
                            'final_p': self.trainer.p, 'target_p': self.p_max,
                            'warmup_steps': self.config.warmup_steps,
                            'first_p_update_epoch': updates[0]['epoch'] if updates else None,
                            'target_reached': self.trainer.p >= self.p_max}}
