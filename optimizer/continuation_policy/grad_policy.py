"""Spend CI growth on increasing p, using a local fixed-weight CI derivative."""
from .policy import ContinuationPolicy, finite_real


class GradPolicy(ContinuationPolicy):
    """After enough CI growth, predict a p increase that returns CI near target_ci.

    growth_threshold: Required CI gain since this p stage began; > 0, default 1e-6.
        After a p change, the baseline is its ACTUAL rescored CI, not a prediction.
    target_ci: Predicted CI AFTER the p step, default 1e-6; this is not a drop size.
    min_ci: Do not step below this current CI, default 1e-6.
    max_step: Positive cap on Δp, default 0.0001; limits a local linear prediction.
    max_p: Optional finite p ceiling for the chosen channel.
    dynamic_window_decay: True (default) waits longer than twice the running mean
        of completed p-stage waits. False uses fixed decay_patience throughout.
    window_decay: Multiplier retained per reduction, default 0.9; 0 < value < 1.
        Thus 0.9 removes 10% of the growth window, not 90%.
    decay_patience: Positive Python int, default 50 (provisional). Used before any
        completed stage and in fixed mode. None disables all window decay.
        After a reduction or p change, restart the wait before another reduction.
    min_growth_threshold: Positive lower bound, at most growth_threshold. None
        defaults to the initial window / 1000. Decayed windows persist across p steps.

    current_growth_threshold: Effective window; growth_threshold stays the initial config.
    windowHistory: One diagnostic record per update: gain/window/wait/decision.
    decayHistory: Actual window reductions with old/new thresholds and epoch/p.
    average_wait/completedWindowWaits: Mean and individual positive epoch counts
        between accepted p steps, available as of the most recent policy check.
        These logs describe the history most recently checked. Schedules are
        reconstructed from summaries for a new run or when switching histories;
        repeated checks of the same history do not add reductions.

    For a finite negative slope, Δp=(CI-target_ci)/(-dCI/dp), capped by max_step
    and max_p. Missing/nonnegative slopes return 0; nonfinite derivatives raise.
    The derivative is taken at the optimizer's best
    weights, held fixed. The refreshed CI can differ from this approximation,
    including when rescoring selects a different best model. No line search.
    """
    needs_p_gradient = True

    def __init__(self, *, growth_threshold=1e-6, target_ci=1e-6, min_ci=1e-6,
                 max_step=1e-4, max_p=None, dynamic_window_decay=True,
                 window_decay=.9, decay_patience=50, min_growth_threshold=None):
        self.growth_threshold = finite_real('growth_threshold', growth_threshold, positive=True)
        self.target_ci = finite_real('target_ci', target_ci)
        self.min_ci = finite_real('min_ci', min_ci)
        self.max_step = finite_real('max_step', max_step, positive=True)
        self.max_p = None if max_p is None else finite_real('max_p', max_p)
        if decay_patience is not None and (isinstance(decay_patience, bool)
                                           or not isinstance(decay_patience, int) or decay_patience < 1):
            raise ValueError('decay_patience must be a positive Python int or None.')
        self.decay_patience = decay_patience
        if not isinstance(dynamic_window_decay, bool):
            raise TypeError('dynamic_window_decay must be bool.')
        self.dynamic_window_decay = dynamic_window_decay
        self.window_decay = finite_real('window_decay', window_decay, positive=True)
        if self.window_decay >= 1:
            raise ValueError('window_decay must be less than 1.')
        floor = self.growth_threshold/1000 if min_growth_threshold is None else min_growth_threshold
        # At the smallest representable scale, retain the positive initial floor.
        if min_growth_threshold is None and floor == 0:
            floor = self.growth_threshold
        self.min_growth_threshold = finite_real('min_growth_threshold', floor, positive=True)
        if self.min_growth_threshold > self.growth_threshold:
            raise ValueError('min_growth_threshold cannot exceed growth_threshold.')
        self._reset_history(None)

    def checkIf_step(self, history):
        """Update the growth window, then return the bounded gradient-based p increment.

        A miss waits beyond twice the completed-stage mean in dynamic mode; before
        the first completion, or in fixed mode, it waits decay_patience epochs.
        Meeting the growth window or starting a new p stage restarts the timer.
        One reduction can make the gain sufficient immediately. CI/slope/p gates
        still apply; the next reduction must wait for another complete interval.
        """
        if not history:
            return 0.0
        if (self._history_root is not history[0] or len(history) < self._history_index
                or self._history_index and history[self._history_index-1] is not self._last_summary):
            self._reset_history(history[0])
        for row in history[self._history_index:]:
            self._observe(row)
        self._history_index = len(history)
        self._last_summary = history[-1]
        return self._last_step

    @property
    def average_wait(self):
        """Running arithmetic mean of completed, nonzero p-stage waits, or None."""
        return self._wait_total/self._wait_count if self._wait_count else None

    def _reset_history(self, root):
        """Start/reconstruct one run; equal-valued initial summaries can belong to different runs."""
        self._history_root, self._history_index = root, 0
        self._last_summary = None
        self.current_growth_threshold = self.growth_threshold
        self.windowHistory, self.decayHistory = [], []
        self.completedWindowWaits = []
        self._wait_total, self._wait_count = 0, 0
        self._stage_p, self._baseline_ci, self._wait_since = None, None, 0
        self._stage_started_epoch = 0
        self._last_step = 0.0

    def _observe(self, current):
        """Process one previously unseen summary and keep the adaptation log."""
        if (self._stage_p is None or current.event in ('initial', 'p_step')
                or current.p != self._stage_p):
            if current.event == 'p_step' and self._stage_p is not None and current.p != self._stage_p:
                completed = current.epoch - self._stage_started_epoch
                if completed > 0:
                    self.completedWindowWaits.append(completed)
                    self._wait_total += completed
                    self._wait_count += 1
            self._stage_p, self._baseline_ci = current.p, current.ci
            self._stage_started_epoch = current.epoch
            self._wait_since, self._last_step = current.epoch, 0.0
            return
        growth = current.ci - self._baseline_ci
        waited = current.epoch - self._wait_since
        before = self.current_growth_threshold
        delay, mode = self._decay_schedule()
        due = delay is not None and (waited > delay if mode == 'dynamic' else waited >= delay)
        at_ceiling = self.max_p is not None and current.p >= self.max_p
        if growth >= before or at_ceiling:
            self._wait_since = current.epoch
        elif due:
            self.current_growth_threshold = max(self.min_growth_threshold, before*self.window_decay)
            self._wait_since = current.epoch
        decayed = self.current_growth_threshold < before
        if decayed:
            self.decayHistory.append(dict(epoch=current.epoch, p=current.p, ci=current.ci,
                                          ci_growth=growth, waited_epochs=waited,
                                          old_threshold=before, new_threshold=self.current_growth_threshold,
                                          average_wait=self.average_wait, decay_after=delay, decay_mode=mode))
        self._last_step, reason = self._p_increment(current, growth)
        self.windowHistory.append(dict(epoch=current.epoch, p=current.p, ci=current.ci, ci_growth=growth,
                                       growth_threshold=self.current_growth_threshold, waited_epochs=waited,
                                       decayed=decayed, proposed_p_step=self._last_step, reason=reason,
                                       average_wait=self.average_wait, decay_after=delay, decay_mode=mode))

    def _decay_schedule(self):
        """Dynamic patience follows observed stage duration; fixed patience bootstraps it."""
        if self.decay_patience is None:
            return None, 'disabled'
        if self.dynamic_window_decay and self.average_wait is not None:
            return 2*self.average_wait, 'dynamic'
        return self.decay_patience, 'bootstrap' if self.dynamic_window_decay else 'fixed'

    def _p_increment(self, current, growth):
        """Keep p-step conditions separate from the growth-window adaptation."""
        if self.max_p is not None and current.p >= self.max_p:
            return 0.0, 'at_max_p'
        if growth < self.current_growth_threshold:
            return 0.0, 'window_not_met'
        if current.ci < self.min_ci:
            return 0.0, 'below_min_ci'
        if current.ci <= self.target_ci:
            return 0.0, 'at_target'
        slope = current.dci_dp
        if slope is None:
            return 0.0, 'slope_unavailable'
        slope = finite_real('dci_dp', slope)
        if slope >= 0:
            return 0.0, 'nonnegative_slope'
        step = min(self.max_step, (current.ci - self.target_ci) / -slope)
        step = step if self.max_p is None else max(0.0, min(step, self.max_p - current.p))
        return step, 'step'
