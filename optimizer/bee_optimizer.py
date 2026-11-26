"""Bees backend interface; its optimization algorithm is a later implementation."""
from .optimizer import Optimizer


class BeeOptimizer(Optimizer):
    """Bees optimizer; update implementation pending.

    Native bees_algorithm.BeesParameters hyperparameters (defaults shown):
        optimConfig = {
            optimizerType: "Bee",
            n_scouts: int = 10,                # Scouts used only for global search.
            n_sites: int = 5,                  # Selected sites searched locally.
            n_elite_sites: int = 1,            # Elite subset of selected sites.
            n_foragers_site: int = 10,         # Recruits per non-elite site.
            n_foragers_elite: int = 15,         # Recruits per elite site.
            stagnation_limit: int = 10,        # Failed searches before abandonment.
            shrink_factor: float = 0.2,        # Fractional search-radius reduction.
        }

    These are native backend settings; this placeholder only stores the config.
    _step must maintain the population, an independent bestModel, and history.
    """

    def _step(self):
        """Perform one Bees iteration at the fixed objective; implementation pending.

        Required: evaluate the initial incumbent and the iteration's candidates.
        Leave the live model at the best current member. Replace self.bestModel with
        an independent candidate copy only on strict improvement; retain it on ties
        or worse scores. Nonfinite scores raise FloatingPointError; objective failures
        propagate without a completed record. On success append one history record.

        Use absolute positions consistently; repeated displacement additions must not
        introduce evaluation-order drift. Do not increment epoch or invoke policies.
        Return a backend result. Currently raises NotImplementedError before updating.
        """
        raise NotImplementedError('BeeOptimizer update step is not implemented yet.')

    def refreshObjective(self):
        """Rescore retained sites, the live model, and saved incumbent after the objective changes.

        Compare only scores at the new objective and reselect self.bestModel.
        Return None; do not optimize, increment epoch, append/rewrite history, or
        invoke policies. Recovery from failed rescoring is deferred with the backend
        implementation. Currently raises NotImplementedError before rescoring.
        """
        raise NotImplementedError('BeeOptimizer objective refresh is not implemented yet.')
