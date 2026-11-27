"""A fixed p increment after a fixed number of optimization updates."""
from .policy import ContinuationPolicy, finite_real, stage_start


class NaivePolicy(ContinuationPolicy):
    """Increase p by p_step every every_epochs updates at the same p.

    every_epochs: Positive Python int; interval starts at the initial observation
        and restarts after each successful p change. No CI/gradient condition.
    p_step: Positive fixed increment, default 0.0001.
    max_p: Optional finite upper bound; shorten the final step to reach it exactly.
        At/above the bound, return 0. Set this for your channel's valid p range.
    """
    def __init__(self, *, every_epochs=10, p_step=1e-4, max_p=None):
        if isinstance(every_epochs, bool) or not isinstance(every_epochs, int) or every_epochs < 1:
            raise ValueError('every_epochs must be a positive Python int.')
        self.every_epochs = every_epochs
        self.p_step = finite_real('p_step', p_step, positive=True)
        self.max_p = None if max_p is None else finite_real('max_p', max_p)

    def checkIf_step(self, history):
        """Wait for the interval, then return the fixed/bound-limited increment."""
        if not history or history[-1].epoch - stage_start(history).epoch < self.every_epochs:
            return 0.0
        return self.p_step if self.max_p is None else max(0.0, min(self.p_step, self.max_p - history[-1].p))
