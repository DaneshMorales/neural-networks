"""Choose p increments from short optimization summaries; the optimizer applies them."""
from .policy import ContinuationPolicy, ContinuationSummary
from .naive_policy import NaivePolicy
from .grad_policy import GradPolicy

__all__ = ['ContinuationPolicy', 'ContinuationSummary', 'NaivePolicy', 'GradPolicy']
