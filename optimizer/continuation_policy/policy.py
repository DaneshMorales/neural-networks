"""The continuation interface and its small, graph-free input records."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Sequence


@dataclass(frozen=True)
class ContinuationSummary:
    """One observation, at fixed p and the optimizer's best retained weights.

    epoch: Completed optimization updates. A p change does not increment it.
    p: Scalar channel parameter used to evaluate ci.
    ci: Cached bestValue at THIS p; never an old-p best score.
    dci_dp: Optional partial derivative at fixed weights, not through training.
    event: 'initial', 'update' (before continuation), or 'p_step' (after rescore).
    objective_version: Backend's objective-refresh counter.
    """
    epoch: int
    p: float
    ci: float
    dci_dp: float | None = None
    event: str = 'update'
    objective_version: int = 0


class ContinuationPolicy(ABC):
    """Decide how far to increase p; do not mutate the model or run optimization.

    The optimizer passes its chronological summaries, including the current
    completed update. Return a finite, nonnegative increment; 0 means wait.
    Set needs_p_gradient=True to request dci_dp on each update summary. This costs
    one extra objective evaluation on an independent best-model copy per check.
    Policies are held by reference. The supplied policies keep their scheduling
    state in the history, so repeated train() calls continue the same schedule.
    """
    needs_p_gradient = False

    @abstractmethod
    def checkIf_step(self, history: Sequence[ContinuationSummary]) -> float:
        """Return Δp from read-only summaries; empty history must return 0.

        A successful change adds a 'p_step' observation at the SAME epoch with
        the actual rescored CI. Use that as the next stage's baseline. Inspect
        history only; applying p, rebuilding channels, rescoring and logging are
        optimizer responsibilities. See README.md for fields and examples.
        """
        raise NotImplementedError


def stage_start(history):
    """First observation at the current p, including its post-change CI baseline."""
    current = history[-1]
    first = len(history) - 1
    while first > 0 and history[first - 1].p == current.p:
        first -= 1
    return history[first]


def finite_real(name, value, *, positive=False):
    """Normalize configuration numbers; reject bool, tensors, NaN and infinity."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real number.')
    value = float(value)
    if not isfinite(value) or (positive and value <= 0):
        raise ValueError(f'{name} must be finite' + (' and > 0.' if positive else '.'))
    return value
