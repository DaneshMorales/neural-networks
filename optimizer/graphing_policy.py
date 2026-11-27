"""Graphing interface; AdamPlotter, BeePlotter, and PSOPlotter supply monitoring."""
from abc import ABC, abstractmethod


class GraphingPolicy(ABC):
    """Optional display policy, separate from the backend's numerical updates.

    Passed to Optimizer as graphingPolicy. start()/finish() wrap each train()
    call; afterStep() also runs for direct step() calls. Implementations should
    reuse their display, keep numerical state unchanged, and clean up resources
    in finish(). The optimizer does not copy or reset the policy.
    """

    def start(self, optimizer):
        """Prepare a display before train() runs its updates; default is a no-op.

        optimizer is the live Optimizer, possibly already trained by earlier
        calls. This hook also runs for train(0), but not for a direct step().
        Return None; the return value is ignored.
        """
        pass

    @abstractmethod
    def afterStep(self, optimizer):
        """Read optimizer state and update the display after continuation.

        The backend has appended its history record and epoch is incremented.
        If continuation changed p, the live scores now belong to the new p,
        while that step's record describes the preceding update at the old p.
        Keep those p/CI pairs separate. AdamPlotter captures observed refreshes;
        BeePlotter and PSOPlotter read update history and separate refreshHistory.

        Return None; the return value is ignored. Avoid mutating models, cached
        scores, epoch, or history. Exceptions propagate to the training caller.
        """
        raise NotImplementedError

    def finish(self, optimizer):
        """Finalize the display after train(); optional no-op returning None.

        Called after the progress bar is closed, including on start/update/policy
        failure. Tolerate partial setup and avoid raising during cleanup: a cleanup
        error can mask the original exception. If closing the progress bar itself
        raises, this hook is skipped. Direct step() calls do not invoke finish.
        """
        pass
