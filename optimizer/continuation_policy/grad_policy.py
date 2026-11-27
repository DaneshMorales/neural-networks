"""Spend CI growth on increasing p, using a local fixed-weight CI derivative."""
from .policy import ContinuationPolicy, finite_real, stage_start


class GradPolicy(ContinuationPolicy):
    """After enough CI growth, predict a p increase that returns CI near target_ci.

    growth_threshold: Required CI gain since this p stage began; > 0, default 1e-6.
        After a p change, the baseline is its ACTUAL rescored CI, not a prediction.
    target_ci: Predicted CI AFTER the p step, default 1e-6; this is not a drop size.
    min_ci: Do not step below this current CI, default 1e-6.
    max_step: Positive cap on Δp, default 0.0001; limits a local linear prediction.
    max_p: Optional finite p ceiling for the chosen channel.

    For a finite negative slope, Δp=(CI-target_ci)/(-dCI/dp), capped by max_step
    and max_p. Missing/nonnegative slopes return 0; nonfinite derivatives raise.
    The derivative is taken at the optimizer's best
    weights, held fixed. The refreshed CI can differ from this approximation,
    including when rescoring selects a different best model. No line search.
    """
    needs_p_gradient = True

    def __init__(self, *, growth_threshold=1e-6, target_ci=1e-6, min_ci=1e-6,
                 max_step=1e-4, max_p=None):
        self.growth_threshold = finite_real('growth_threshold', growth_threshold, positive=True)
        self.target_ci = finite_real('target_ci', target_ci)
        self.min_ci = finite_real('min_ci', min_ci)
        self.max_step = finite_real('max_step', max_step, positive=True)
        self.max_p = None if max_p is None else finite_real('max_p', max_p)

    def checkIf_step(self, history):
        """Return a bounded linear prediction only after the growth/CI/slope checks."""
        if not history:
            return 0.0
        current = history[-1]
        if (current.ci - stage_start(history).ci < self.growth_threshold
                or current.ci < self.min_ci or current.ci <= self.target_ci):
            return 0.0
        slope = current.dci_dp
        if slope is None:
            return 0.0
        slope = finite_real('dci_dp', slope)
        if slope >= 0:
            return 0.0
        step = min(self.max_step, (current.ci - self.target_ci) / -slope)
        return step if self.max_p is None else max(0.0, min(step, self.max_p - current.p))
