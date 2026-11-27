"""Extension point for a continuation policy; no scheduling policy is imposed."""
from abc import ABC, abstractmethod


class ContinuationPolicy(ABC):
    """Optional rule for changing the problem after a completed backend step.

    Passed to Optimizer as continuationPolicy. Implement afterStep to inspect
    the optimizer and, if needed, change p/channel state used by its objective.
    Bounds, scheduling, and policy event logs belong to a future implementation.
    The optimizer neither copies nor resets this policy's internal state.
    """

    @abstractmethod
    def afterStep(self, optimizer):
        """Inspect the completed update; optionally change the objective.

        Args:
            optimizer: Optimizer whose epoch has already been incremented and
                whose backend has saved its incumbent and step history record.

        On a change, update p and regenerate the channel/Kraus operators used by
        the objective, then call optimizer.refreshObjective() before returning.
        Updating a config dictionary alone does not rebuild captured operators.
        Refreshing avoids stale population, personal-best, and incumbent scores.

        Do not take another optimizer step, increment epoch, or rewrite the
        completed update's history record. Graphing runs after this hook, so it
        observes the refreshed state. Return None; the return value is ignored.
        A raised exception propagates after the backend update has completed.
        """
        raise NotImplementedError
