"""Feed-forward wavefunctions and input labels for the channel experiments."""

from collections.abc import Callable

import torch
from qucumber.utils import cplx
from torch import nn

from .algebra import inputLabels


def ff_labels(
    n_qubits_sys: int,
    n_qubits_ref: int,
    state_structure: str = "raw",
    encoding: str = "bitstring",
) -> torch.Tensor:
    """Build the input label for each computational basis state.

    Args:
        n_qubits_sys: Number n of system qubits.
        n_qubits_ref: Number m of reference qubits.
        state_structure: "raw" uses both strings. "symmetric" uses the reference
            string and the system Hamming weight. "schmidt" uses one shared
            string and requires m == n.
        encoding: "bitstring" uses 0 or 1 per qubit. "one-hot" uses [1, 0] or
            [0, 1]. "d-ary" scales digit j to j/(d-1), giving 0 or 1 for qubits.
    Returns:
        Raw or symmetric: float64 [2**m, 2**n, label_length].
            labels[r, a] lists the reference entries first.
        Schmidt: float64 [2**n, label_length], one label per shared string.

    With bitstring encoding, reference 1 and system 011 give [1, 0, 1, 1]
    for a raw state and [1, 2] for a symmetric state.
    """
    m, n = n_qubits_ref, n_qubits_sys

    if n < 1 or m < 0:
        raise ValueError(
            "Use at least one system qubit and a nonnegative reference count."
        )
    if state_structure not in ("raw", "symmetric", "schmidt"):
        raise ValueError("Choose raw, symmetric, or schmidt.")
    if state_structure == "schmidt" and m != n:
        raise ValueError(
            "Schmidt labels require equal numbers of reference and system qubits."
        )

    if not isinstance(encoding, str) or encoding not in (
        "bitstring",
        "one-hot",
        "d-ary",
    ):
        raise ValueError("Choose bitstring, one-hot, or d-ary.")

    if state_structure == "raw":
        return inputLabels(m=m, n=n, encoding=encoding)

    if state_structure == "schmidt":
        # The two registers share one string. Using m=0 generates each string once.
        # inputLabels returns [1, 2**n, label_length]. [0] drops the first axis
        # and keeps all 2**n strings, giving [2**n, label_length] as desired.
        return inputLabels(m=0, n=n, encoding=encoding)[0]

    # Raw and Schmidt labels return above, so this block handles symmetric labels.
    bits = inputLabels(m=m, n=n, encoding="bitstring")

    # Split each label after its m reference bits.
    reference, system = bits.split([m, n], dim=-1)

    # Count the ones in each system string to get its Hamming weight.
    hamming_weight = system.sum(dim=-1, keepdim=True)

    if encoding == "one-hot":
        # Convert each reference bit to a one-hot pair.
        pairs = nn.functional.one_hot(reference.long(), num_classes=2)
        # Flatten the pairs into a single reference label.
        reference = pairs.flatten(start_dim=-2)

    # Append the system Hamming weight as the last entry of each label.
    return torch.cat((reference, hamming_weight), dim=-1)


class Cosine(nn.Module):
    """Apply cosine elementwise, preserving the input shape and Torch gradients."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cosine activation function used in the paper"""
        return torch.cos(x)


ACTIVATIONS = {
    "Cosine": Cosine,
    "Tanh": nn.Tanh,
    "ReLU": nn.ReLU,
    "Sigmoid": nn.Sigmoid,
    "Identity": nn.Identity,
}


def activation_name(activation: str | Callable[[], nn.Module]) -> str:
    """Return the registered activation name used in JSON and model checkpoints.

    Accept a name in ACTIVATIONS or its zero-argument module factory, such as
    Cosine or nn.Tanh. Register another factory in ACTIVATIONS before using it
    through Model, and register it again before loading in a fresh process.
    Unregistered names/factories raise ValueError before training starts.
    """
    if isinstance(activation, str) and activation in ACTIVATIONS:
        return activation
    for name, factory in ACTIVATIONS.items():
        if activation is factory:
            return name
    raise ValueError(
        f"Unknown activation {activation!r}; register it in ACTIVATIONS."
    )


class FeedForwardState(nn.Sequential):
    """Build complex amplitudes from raw or symmetric labels."""

    def psi_RA(self, labels: torch.Tensor) -> torch.Tensor:
        """Return the real and imaginary parts of each unnormalized amplitude.

        getState combines and normalizes them.

        Args:
            labels: torch.Tensor [2**m, 2**n, label_length] from ff_labels.
                A symmetric label ends with the system Hamming weight.
        Returns:
            torch.Tensor [2, 2**m, 2**n]. [0,r,s] contains real parts and [1,r,s]
            holds imaginary parts.
        """

        # Run every label through the same FF.
        outputs = self(labels)  # [2**m, 2**n, 2]

        # Cartesian coordinates
        if self.readout == "cartesian":
            real_part = outputs[..., 0]
            imaginary_part = outputs[..., 1]
            return cplx.make_complex(real_part, imaginary_part)

        # Polar readout from Eq. (8) of Bausch and Leditzky.
        log_magnitude = outputs[..., 0]
        phase = outputs[..., 1]
        amplitude = torch.exp(torch.complex(log_magnitude, phase))
        return cplx.make_complex(amplitude.real, amplitude.imag)


class SchmidtFeedForwardState(FeedForwardState):
    """Assign an amplitude to each pair of matching reference and system strings."""

    def psi_RA(self, labels: torch.Tensor) -> torch.Tensor:
        """Build the Schmidt FF amplitudes for matching reference and system strings.

        Args:
            labels: torch.Tensor [2**n, label_length], one row per n-bit string.
                For example, the label 101 stands for |101>_R |101>_A.
        Returns:
            torch.Tensor [2, 2**n, 2**n]. Entry [0, r, a] holds the unnormalized
            amplitude for reference r and system a. It is zero when r != a.
            Entry [1, r, a] holds the imaginary part, which is always zero.
        """
        # The FF gives one log amplitude per shared string. Squeeze [2**n, 1] to [2**n].
        log_amplitudes = self(labels).squeeze(-1)

        # Exponentiate to get each amplitude. Only matching strings receive it.
        real = log_amplitudes.exp().diag()

        # Each phase can be absorbed into its reference ket, so we use zero imaginary parts.
        return cplx.make_complex(real, torch.zeros_like(real))


def make_ff(
    n_inputs: int,
    hidden_layers: list[tuple[int, str | Callable[[], nn.Module]]],
    readout: str | None = None,
    seed: int | None = None,
    *,
    state_structure: str | None = None,
) -> FeedForwardState:
    """Build a feed-forward network that maps each basis label to amplitude parameters.

    Args:
        n_inputs: Length of one label (labels.shape[-1]).
        hidden_layers: Ordered (positive integer width, activation) pairs.
            Use a zero-argument module factory, such as Cosine or nn.Tanh, or a
            registered string: "Cosine", "Tanh", "ReLU", "Sigmoid", "Identity".
            JSON represents each pair as [width, "ActivationName"]. An empty
            list builds a linear readout without hidden layers. Direct calls
            still accept custom factories without requiring registration.
        readout: "cartesian" or "polar" (default) for raw and symmetric states.
            Schmidt states use "log-real".
        seed: Optional random seed for initializing the network.
        state_structure: "raw", "symmetric", or "schmidt". When omitted,
            "log-real" selects Schmidt and other supported readouts select raw.
    Returns:
        A FeedForwardState with two outputs per label, or a SchmidtFeedForwardState
        with one log magnitude per shared label.
    """

    # Direct calls to make_ff can also specify only the readout.
    if state_structure is None:
        state_structure = "schmidt" if readout == "log-real" else "raw"

    if state_structure in ("raw", "symmetric"):
        if readout not in (None, "cartesian", "polar"):
            raise ValueError(
                "Raw and symmetric states use cartesian or polar readout."
            )
        model = FeedForwardState()
        model.readout = "polar" if readout is None else readout
        n_outputs = 2
    elif state_structure == "schmidt":
        if readout not in (None, "log-real"):
            raise ValueError("Schmidt states use log-real readout.")
        model = SchmidtFeedForwardState()
        model.readout = "log-real"
        n_outputs = 1
    else:
        raise ValueError("Choose raw, symmetric, or schmidt.")

    if seed is not None:
        torch.manual_seed(seed)

    previous_width = n_inputs
    for width, activation in hidden_layers:
        if width < 1:
            raise ValueError("Hidden layer widths must be positive integers.")
        factory = (
            ACTIVATIONS[activation_name(activation)]
            if isinstance(activation, str)
            else activation
        )
        model.append(nn.Linear(previous_width, width, dtype=torch.float64))
        model.append(factory())
        previous_width = width
    model.append(nn.Linear(previous_width, n_outputs, dtype=torch.float64))
    return model.double()


def getState(model: FeedForwardState, labels: torch.Tensor) -> torch.Tensor:
    """Return the normalized quantum state psi_RA produced by the network.

    Args:
        model: Feed-forward network returned by make_ff.
        labels: torch.Tensor [2**m, 2**n, label_length], or [2**n, label_length] for Schmidt.
    Returns:
        psi_RA: torch.Tensor [2**m, 2**n]. Entry [r, a] is the amplitude of
            reference basis string r and system basis string a.
    """

    if getattr(model, "readout", None) in ("polar", "log-real"):
        return _normalized_log_state(model, labels)
    # Combine the network's two real components into one complex amplitude per label.
    real_part, imaginary_part = model.psi_RA(labels)
    amplitudes = torch.complex(real_part, imaginary_part)
    # Normalize over all reference and system labels.
    return amplitudes / torch.linalg.vector_norm(amplitudes)


def initialize_nn_state(
    n_qubits_sys: int,
    n_qubits_ref: int,
    hidden_layers: list[tuple[int, str | Callable[[], nn.Module]]],
    readout: str | None = None,
    seed: int | None = None,
    *,
    state_structure: str = "raw",
    encoding: str = "bitstring",
) -> tuple[FeedForwardState, torch.Tensor, torch.Tensor]:
    """Initialize a feed-forward network and its normalized state.

    Args:
        n_qubits_sys: Number n of system qubits.
        n_qubits_ref: Number m of reference qubits.
        hidden_layers: List of (width, activation) pairs, using the names or
            zero-argument module factories accepted by make_ff.
        readout: Output coordinates. Defaults to "polar" or, for Schmidt, "log-real".
        seed: Optional seed for random initialization.
        state_structure: "raw", "symmetric", or "schmidt".
        encoding: "bitstring" (default), "one-hot", or "d-ary".
    Returns:
        model: Initialized feed-forward network.
        labels: torch.Tensor [2**m, 2**n, label_length], or [2**n, label_length] for Schmidt.
        psi_RA: Initial normalized quantum state [2**m, 2**n].
    """
    labels = ff_labels(
        n_qubits_sys,
        n_qubits_ref,
        state_structure=state_structure,
        encoding=encoding,
    )
    model = make_ff(
        labels.shape[-1],
        hidden_layers,
        readout,
        seed,
        state_structure=state_structure,
    )
    return model, labels, getState(model, labels)


def _normalized_log_state(
    model: FeedForwardState, labels: torch.Tensor
) -> torch.Tensor:
    """Normalize polar or Schmidt amplitudes without exponentiating a large common offset."""
    outputs = model(labels)
    log_magnitude = outputs[..., 0]
    # This common scale cancels in the normalization. The largest magnitude becomes 1.
    magnitude = torch.exp(log_magnitude - log_magnitude.max())
    if model.readout == "log-real":
        coefficients = magnitude / torch.linalg.vector_norm(magnitude)
        return torch.diag(
            torch.complex(coefficients, torch.zeros_like(coefficients))
        )

    amplitudes = torch.polar(magnitude, outputs[..., 1])
    return amplitudes / torch.linalg.vector_norm(amplitudes)
