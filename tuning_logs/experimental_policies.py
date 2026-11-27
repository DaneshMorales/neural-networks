"""Study-only continuation variants. The repository's GradPolicy is unchanged."""

from optimizer import GradPolicy


class ReserveGradPolicy(GradPolicy):
    """Spend an existing CI reserve even when no additional growth is available.

    All GradPolicy settings retain their meanings. reserve_multiple (default 10)
    permits an extra p step when CI >= reserve_multiple * target_ci, CI >= min_ci,
    and the fixed-weight slope is negative. The same linear prediction, max_step
    and max_p limits apply. Below that reserve, the normal growth gate applies.

    This tests the observed plateau with high residual CI; it is an experimental
    tuning variant, not a change to the supplied GradPolicy's contract/defaults.
    """

    def __init__(self, *, reserve_multiple=10, **kwargs):
        super().__init__(**kwargs)
        if isinstance(reserve_multiple, bool) or not isinstance(
            reserve_multiple, (int, float)
        ):
            raise TypeError("reserve_multiple must be a finite number greater than 1.")
        if not 1 < float(reserve_multiple) < float("inf"):
            raise ValueError("reserve_multiple must be a finite number greater than 1.")
        if self.target_ci <= 0:
            raise ValueError("ReserveGradPolicy requires target_ci > 0.")
        self.reserve_multiple = float(reserve_multiple)

    def checkIf_step(self, history):
        step = super().checkIf_step(history)
        if step or not history:
            return step
        latest = history[-1]
        if latest.ci < max(self.min_ci, self.reserve_multiple * self.target_ci):
            return 0.0
        if latest.dci_dp is None or latest.dci_dp >= 0:
            return 0.0
        step = min(self.max_step, (latest.ci - self.target_ci) / (-latest.dci_dp))
        if self.max_p is not None:
            step = min(step, max(0, self.max_p - latest.p))
        if step > 0:
            self.windowHistory[-1].update(proposed_p_step=step, reason="ci_reserve")
        return step
