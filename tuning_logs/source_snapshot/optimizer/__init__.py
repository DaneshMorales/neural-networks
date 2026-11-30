"""Public imports for the optimizer interface.

Use generateOptimizer(model, config, objective=...) to select a backend.
Optimizer documents the shared state and subclass obligations; the two policy
classes document optional hooks. Adam, Bee, and PSO updates are implemented.
"""
from .optimizer import Optimizer
from .adam_optimizer import AdamOptimizer
from .bee_optimizer import BeeOptimizer
from .pso_optimizer import PSOOptimizer
from .factory import generateOptimizer
from .continuation_policy import ContinuationPolicy, ContinuationSummary, NaivePolicy, GradPolicy
from .graphing_policy import GraphingPolicy
from .adam_plotter import AdamPlotter
from .pso_plotter import PSOPlotter
from .bee_plotter import BeePlotter

__all__ = ['Optimizer', 'AdamOptimizer', 'BeeOptimizer', 'PSOOptimizer',
           'generateOptimizer', 'ContinuationPolicy', 'ContinuationSummary', 'NaivePolicy', 'GradPolicy',
           'GraphingPolicy', 'AdamPlotter', 'PSOPlotter', 'BeePlotter']
