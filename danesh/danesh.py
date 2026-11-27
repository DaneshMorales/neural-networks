"""Keep older `from danesh import ...` notebook cells working after the split into utils."""

# A notebook opened in danesh/ can import this file directly.
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[1])
    if _root not in _sys.path:
        _sys.path.insert(0, _root)

# These names were also exposed by the original notebook module.
import csv
from collections.abc import Callable
from copy import deepcopy
from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pygmo as pg
import torch
from bees_algorithm import BeesAlgorithm, BeesParameters, SearchSpace
from IPython.display import Math, display
from qucumber.utils import cplx
from torch import nn
from torch.nn.utils import vector_to_parameters
from torch_pso import GenericPSO, ParticleSwarmOptimizer
from tqdm.auto import trange

from utils.algebra import applyChannel_toPure, inputLabels, schmidt_codewords, show_codewords
from utils.channels import depolarizingKraus, generalizedAmplitudeDampingKraus, paper_target
from utils.entropies import ci_rate, coherentInformation
from utils.ff_state import (
    Cosine, FeedForwardState, SchmidtFeedForwardState, ff_labels,
    getState, initialize_nn_state, make_ff,
)
from utils.ff_training import (
    BeesFFOptimizer, PagmoFFProblem, ff_loss, gradient_step, pso_step, train_ff,
)
