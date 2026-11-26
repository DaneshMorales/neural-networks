"""Select an optimizer class from the public optimizer configuration."""
from .adam_optimizer import AdamOptimizer
from .bee_optimizer import BeeOptimizer
from .pso_optimizer import PSOOptimizer


def generateOptimizer(model, optimConfig, *, objective=None,
                      continuationPolicy=None, graphingPolicy=None):
    """Create the optimizer selected by optimConfig.

    optimConfig = {
        optimizerType: "Adam" | "Bee" | "PSO",  # Required; case-sensitive.
        **kwargs: Any,                        # Backend hyperparameters.
    }

    model is the live model; objective(model) returns a real scalar to maximize.
    continuationPolicy and graphingPolicy are optional policy objects.
    Hyperparameter meanings are listed on the selected optimizer class.

    Returns a fresh optimizer with an independent config, epoch zero, and empty history.
    Raises ValueError when optimizerType is missing or unsupported.
    Adam/PSO validate kwargs and initialize backend state; Bee remains a placeholder.
    Non-dict configs/non-string selectors are outside the contract; type errors
    are not normalized. Direct Adam construction also validates its selector.
    """
    classes = {'Adam': AdamOptimizer, 'Bee': BeeOptimizer, 'PSO': PSOOptimizer}
    optimizerType = optimConfig.get('optimizerType')
    if optimizerType not in classes:
        raise ValueError(f'Unknown optimizerType {optimizerType!r}; choose Adam, Bee, or PSO.')
    return classes[optimizerType](model, optimConfig, objective=objective,
                                  continuationPolicy=continuationPolicy,
                                  graphingPolicy=graphingPolicy)
