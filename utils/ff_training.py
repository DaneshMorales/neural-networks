"""Train feed-forward wavefunctions by maximizing coherent information per use."""

from copy import deepcopy
from math import isfinite

import numpy as np
import torch
from bees_algorithm import BeesAlgorithm, BeesParameters, SearchSpace
from torch.nn.utils import vector_to_parameters
from torch_pso import GenericPSO
from tqdm.auto import trange

from .entropies import ci_rate
from .ff_state import FeedForwardState, getState


def ff_loss(
    model: FeedForwardState,
    labels: torch.Tensor,
    kraus: torch.Tensor,
    n_qubits_sys: int,
) -> torch.Tensor:
    """Compute the loss for the current network weights.

    Args:
        model: Feed-forward network with the current weights.
        labels: torch.Tensor [2**m, 2**n, label_length], or [2**n, label_length] for Schmidt.
        kraus: torch.Tensor [k, 2, 2] with k single-use channel operators.
        n_qubits_sys: Number of system qubits.
    Returns:
        Scalar torch.Tensor equal to the negative coherent information per channel use.
    """
    psi_RA = getState(model, labels)
    rate = ci_rate(psi_RA, kraus, n_qubits_sys)
    return -rate


def gradient_step(
    optimizer: torch.optim.SGD | torch.optim.Adam,
    model: FeedForwardState,
    labels: torch.Tensor,
    kraus: torch.Tensor,
    n_qubits_sys: int,
) -> None:
    """Take one gradient step with Adam or SGD.

    Args:
        optimizer: SGD or Adam, built with model.parameters().
        model: Feed-forward network whose weights the optimizer updates.
        labels: torch.Tensor from ff_labels.
        kraus: torch.Tensor Kraus operators [k, 2, 2].
        n_qubits_sys: Number n of system qubits sent through the channel.
    Returns:
        None. The optimizer updates the model weights in place.
    """
    optimizer.zero_grad()
    loss = ff_loss(model, labels, kraus, n_qubits_sys)
    loss.backward()
    optimizer.step()


def pso_step(
    optimizer: GenericPSO,
    model: FeedForwardState,
    labels: torch.Tensor,
    kraus: torch.Tensor,
    n_qubits_sys: int,
) -> None:
    """Move and score the swarm for one iteration.

    Args:
        optimizer: PyTorch particle swarm optimizer built from the FF parameters.
        model: Feed-forward network whose weights the optimizer updates.
        labels: torch.Tensor Input labels returned by initialize_nn_state.
        kraus: torch.Tensor Kraus operators [k, 2, 2].
        n_qubits_sys: Number n of system qubits sent through the channel.
    Returns:
        None. The optimizer puts the best particle's weights into the model.
    """
    # PSO calls ff_loss after loading each particle's weights into the model.
    optimizer.step(lambda: ff_loss(model, labels, kraus, n_qubits_sys))


class BeesFFOptimizer:
    """Use the Bees Algorithm to search for the best FF weights and biases."""

    def __init__(
        self,
        model: FeedForwardState,
        labels: torch.Tensor,
        kraus: torch.Tensor,
        n_qubits_sys: int,
        parameters: BeesParameters | None = None,
        bounds: tuple[float, float] = (-5.0, 5.0),
        seed: int | None = None,
        initial_ngh: float = 1.0,
    ) -> None:
        """Set up the colony.

        Args:
            model: FF returned by initialize_nn_state.
            labels: Input labels returned with the model.
            kraus: Single-use channel operators [k, 2, 2].
            n_qubits_sys: Number of system qubits sent through the channel.
            parameters: Numbers of scouts, sites, and foragers.
            bounds: Lowest and highest value a bee can try for each weight or bias.
            seed: Random seed for the colony.
            initial_ngh: Float controlling how far a bee can initially change each weight
            or bias around a selected site. With bounds (-5, 5), 1.0 allows changes
            of up to 5 in either direction, and 0.2 allows changes of up to 1.
        """
        self.model = model
        self.trial_model = deepcopy(model)
        self.labels = labels
        self.kraus = kraus
        self.n_qubits_sys = n_qubits_sys
        self.evaluations = 0

        # Each bee proposes one number per FF weight or bias.
        count = sum(p.numel() for p in model.parameters())
        low, high = bounds
        space = SearchSpace(
            lower=[low] * count,
            upper=[high] * count,
            initial_ngh=[initial_ngh] * count,
        )

        # The package scores its initial colony as soon as it is created.
        self.search = BeesAlgorithm(
            self.loss_at, space, parameters, direction="minimize", seed=seed
        )

    @torch.no_grad()
    def loss_at(self, position: np.ndarray) -> float:
        """Take one candidate weight vector. Return its negative CI per use."""
        params = list(self.trial_model.parameters())
        vector_to_parameters(params[0].new_tensor(position), params)

        loss = ff_loss(
            self.trial_model, self.labels, self.kraus, self.n_qubits_sys
        ).item()
        if not isfinite(loss):
            raise ValueError("Nonfinite loss for a bee candidate.")

        self.evaluations += 1
        return loss

    @torch.no_grad()
    def step(self) -> None:
        """Advance the colony once and put its best weights into the training model."""
        winner = self.search.step().best
        params = list(self.model.parameters())
        vector_to_parameters(params[0].new_tensor(winner.position), params)


def train_ff(
    model: FeedForwardState,
    labels: torch.Tensor,
    kraus: torch.Tensor,
    n_qubits_sys: int,
    optimizer: torch.optim.SGD | torch.optim.Adam | GenericPSO | BeesFFOptimizer,
    steps: int,
) -> tuple[torch.Tensor, list[float], list[float], int]:
    """Train one FF and restore the weights of the lowest-loss recorded state.

    Args:
        model: Initialized feed-forward network. Training updates its weights.
        labels: torch.Tensor [2**m, 2**n, label_length], or [2**n, label_length] for Schmidt.
        kraus: torch.Tensor Kraus operators [k, 2, 2].
        n_qubits_sys: Number n of system qubits.
        optimizer: SGD, Adam, a PyTorch particle swarm optimizer, or BeesFFOptimizer.
        steps: Number of optimizer updates.
    Returns:
        psi_RA: torch.Tensor Normalized quantum state [2**m, 2**n] at the lowest-loss step.
        rates: List of steps + 1 values. rates[t] is the CI in bits/use recorded at step t.
            Step 0 is the initial network. rates[best_step] is the best rate found.
        losses: List of steps + 1 numbers, one loss at each of those steps.
        best_step: Integer index into both lists for the selected state.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative.")


    losses = []
    best_loss = float("inf")
    for step in trange(steps + 1, desc=f"Training {n_qubits_sys} system qubits"):
        # Step zero records the initial network. Later steps update it first.
        if step > 0:
            if isinstance(optimizer, BeesFFOptimizer):
                optimizer.step()
            elif isinstance(optimizer, GenericPSO):
                pso_step(optimizer, model, labels, kraus, n_qubits_sys)
            else:
                gradient_step(optimizer, model, labels, kraus, n_qubits_sys)
        with torch.no_grad():
            loss = ff_loss(model, labels, kraus, n_qubits_sys).item()
        if not isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}.")
        losses.append(loss)

        if loss < best_loss:
            best_loss, best_step = loss, step
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    with torch.no_grad():
        psi_RA = getState(model, labels)
    rates = [-loss for loss in losses]
    return psi_RA, rates, losses, best_step


class PagmoFFProblem:
    """Let Pagmo score candidate weights for a feed-forward network."""

    def __init__(self, model: FeedForwardState, labels: torch.Tensor,
                 kraus: torch.Tensor, n_qubits_sys: int):
        """Store the FF, its input labels, the channel, and the number of system qubits."""
        self.model = model
        self.labels = labels
        self.kraus = kraus
        self.n_qubits_sys = n_qubits_sys

    def get_bounds(self) -> tuple[list[float], list[float]]:
        """Return a lower and upper bound for every FF weight and bias."""
        count = sum(p.numel() for p in self.model.parameters())
        return [-5.0] * count, [5.0] * count

    @torch.no_grad()
    def fitness(self, position: np.ndarray) -> list[float]:
        """Take one vector of FF weights and biases. Return [negative CI per use]."""
        params = list(self.model.parameters())
        vector_to_parameters(params[0].new_tensor(position), params)
        loss = ff_loss(self.model, self.labels, self.kraus, self.n_qubits_sys)
        return [loss.item()]
