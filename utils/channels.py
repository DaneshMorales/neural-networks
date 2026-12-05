from collections.abc import Callable

import torch
if __package__:
    from .algebra import *
else:
    from algebra import *
import numpy as np


def getPauliKraus(kraus_dist: torch.Tensor):
  pauli_operators = torch.tensor([
    [[1, 0],
    [0, 1]],     # id
    [[0, 1],
    [1, 0]],     # X
    [[0, -1j],
    [1j,0]],     # Y
    [[1, 0],
    [0, -1]],     # Z
  ], dtype=torch.complex128)

  return pauli_operators * kraus_dist.sqrt()[:, None, None]

def getDepolKraus(p):
  p = torch.as_tensor(p, dtype=torch.float64)
  return getPauliKraus(torch.stack((1 - 3*p, p, p, p)))
  return getPauliKraus(torch.tensor([(1 - 3*p), p, p, p], dtype=torch.float64))

def getTwoPKraus(p):
  p = torch.as_tensor(p, dtype=torch.float64)
  return getPauliKraus(torch.stack(((1 - 2*p), p, torch.zeros_like(p), p)))

def getIndepKraus(p):
  p = torch.as_tensor(p, dtype=torch.float64)
  return getPauliKraus(torch.stack(((1-p)**2, p*(1-p), p**2, p*(1-p))))

##############################
# DANESH ADDITIONS
##############################
dtype = torch.complex128

I = torch.eye(2, dtype=dtype)
X = torch.tensor([[0, 1],
                  [1, 0]], dtype=dtype)
Y = torch.tensor([[0, -1j],
                  [1j,  0]], dtype=dtype)
Z = torch.tensor([[1,  0],
                  [0, -1]], dtype=dtype)


def depolarizingKraus(p : float) -> torch.Tensor:
    """
        computes the Kraus operators of the depolarizing channel of Eq. (12),
         rho -> (1 - p) rho + p tr(rho) I/2
              = (1 - 3p/4) rho + p/4 (X rho X + Y rho Y + Z rho Z).

        Argument:
            p      : float
                        Depolarizing parameter, between 0 and 4/3.

        Returns    : torch.Tensor [4, 2, 2]
                        Kraus operators of the channel.
    """
    return torch.stack([
        np.sqrt(1 - 3*p/4) * I,
        np.sqrt(p/4) * X,
        np.sqrt(p/4) * Y,
        np.sqrt(p/4) * Z,
    ])                                                  # [4, 2, 2]


def applyDepolarizing(psi_RA : torch.Tensor,
                      p      : float,
                      n      : int) -> torch.Tensor:
    """
        applies the depolarizing channel of Eq. (12) to each of the n qubits
         of A of the bipartite pure state psi_RA. R is left untouched.

        Arguments:
            psi_RA : torch.Tensor of shape [dR ** m, 2 ** n]
                        The input bipartite pure state on R^otimes m and A^otimes n.
            p      : float
                        Depolarizing parameter, between 0 and 4/3.
            n      : int
                        The qubit count on the A system, where channel is applied.

        Returns    : torch.Tensor [dR ** m, dR ** m, 2 ** n, 2 ** n]
                        The channel output of (id_R otimes D_p^{otimes n})(rho_RA),
                        where rho_RA = |psi_RA><psi_RA|.
    """
    return applyChannel_toPure(psi_RA, depolarizingKraus(p), n)


def generalizedAmplitudeDampingKraus(gamma : float,
                                     N     : float) -> torch.Tensor:
    """
        computes the Kraus operators A_1, ..., A_4 of the generalized amplitude
         damping channel of Eq. (9).

        Arguments:
            gamma  : float
                        Damping parameter, between 0 and 1.
            N      : float
                        Thermal-bath parameter, between 0 and 1.

        Returns    : torch.Tensor [4, 2, 2]
                        Kraus operators of the channel.
    """
    A1 = np.sqrt(1 - N) * torch.tensor([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=dtype)
    A2 = np.sqrt(gamma * (1 - N)) * torch.tensor([[0, 1], [0, 0]], dtype=dtype)
    A3 = np.sqrt(N) * torch.tensor([[np.sqrt(1 - gamma), 0], [0, 1]], dtype=dtype)
    A4 = np.sqrt(gamma * N) * torch.tensor([[0, 0], [1, 0]], dtype=dtype)
    return torch.stack([A1, A2, A3, A4])                # [4, 2, 2]


def applyGeneralizedAmplitudeDamping(psi_RA : torch.Tensor,
                                     gamma  : float,
                                     N      : float,
                                     n      : int) -> torch.Tensor:
    """
        applies the generalized amplitude damping channel of Eq. (9) to each of
         the n qubits of A of the bipartite pure state psi_RA. R is left untouched.

        Arguments:
            psi_RA : torch.Tensor of shape [dR ** m, 2 ** n]
                        The input bipartite pure state on R^otimes m and A^otimes n.
            gamma  : float
                        Damping parameter, between 0 and 1.
            N      : float
                        Thermal-bath parameter, between 0 and 1.
            n      : int
                        The qubit count on the A system, where channel is applied.

        Returns    : torch.Tensor [dR ** m, dR ** m, 2 ** n, 2 ** n]
                        The channel output of (id_R otimes A_{gamma,N}^{otimes n})(rho_RA),
                        where rho_RA = |psi_RA><psi_RA|.
    """
    return applyChannel_toPure(psi_RA, generalizedAmplitudeDampingKraus(gamma, N), n)


def paper_target(channel, noise: dict, n: int) -> float | None:
    """Look up the paper's benchmark for the chosen channel.

    Args:
        channel: depolarizingKraus or generalizedAmplitudeDampingKraus.
        noise: Dictionary with p for depolarizing noise, or gamma and N for GAD.
        n: Number of system qubits sent through the channel.
    Returns:
        Published CI in bits per use, or None if this combination has no listed rate.
    """
    # Older notebooks import this file as "channels", newer ones as "utils.channels".
    # The same function loaded both ways has equal code but distinct object identities.
    implementation = getattr(channel, "__code__", None)
    if implementation == depolarizingKraus.__code__ and noise["p"] == 0.2523:
        return {3: 0.00105972, 4: 0.000854292}.get(n)

    # Each row lists the reported GAD neural-code rates for n = 3, 4, 5.
    gad = {
        (0.44035, 0.1): (0.00057598, 0.0012683, 0.00091537),
        (0.41488, 0.2): (0.0016923, 0.0014132, 0.00098025),
        (0.40102, 0.3): (0.0021889, 0.00073635, None),
        (0.39392, 0.4): (0.0023456, 0.0017592, None),
        (0.39169, 0.5): (0.0023948, 0.0017913, 0.0013393),
    }
    if implementation == generalizedAmplitudeDampingKraus.__code__ and n in (3, 4, 5):
        row = gad.get((noise["gamma"], noise["N"]))
        if row is not None:
            return row[n - 3]
    return None

def getGADKraus(N, gamma):
  """Generalized amplitude damping, with fixed equilibrium excited population N.

  N and gamma are real scalars in [0, 1]. At gamma=0 the channel is the
  identity; at gamma=1 every input is sent to diag(1-N, N). N=0 is ordinary
  amplitude damping toward |0>, and N=1 damps toward |1>.

  Return four complex128 Kraus matrices, shape [4, 2, 2], matching the other
  channels. Torch's graph to gamma is preserved for GradPolicy continuation.
  Parameter derivatives are intended for the interior, 0 < gamma < 1.

  Convention/reference: Qiskit Aer amplitude_damping_error, with
  excited_state_population=N and param_amp=gamma:
  https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.amplitude_damping_error.html
  """
  if isinstance(N, bool) or isinstance(gamma, bool):
    raise TypeError('N and gamma must be real scalars, not booleans.')
  for name, value in (('N', N), ('gamma', gamma)):
    if isinstance(value, torch.Tensor) and (value.is_complex() or value.dtype == torch.bool):
      raise TypeError(f'{name} must be a real scalar.')
  gamma = torch.as_tensor(gamma, dtype=torch.float64)
  N = torch.as_tensor(N, dtype=torch.float64, device=gamma.device)
  for name, value in (('N', N), ('gamma', gamma)):
    if value.ndim != 0:
      raise ValueError(f'{name} must be a scalar.')
    if not bool(torch.isfinite(value)) or not bool((value >= 0) & (value <= 1)):
      raise ValueError(f'{name} must lie in [0, 1].')

  zero, one = torch.zeros_like(gamma), torch.ones_like(gamma)
  retained, damped = torch.sqrt(1-gamma), torch.sqrt(gamma)
  down, up = torch.sqrt(1-N), torch.sqrt(N)
  def matrix(a, b, c, d):
    return torch.stack((a, b, c, d)).reshape(2, 2)
  return torch.stack((
    down * matrix(one, zero, zero, retained),
    down * matrix(zero, damped, zero, zero),
    up * matrix(retained, zero, zero, one),
    up * matrix(zero, zero, damped, zero),
  )).to(dtype=torch.complex128)


def getDephrasureKraus(
    q: float | torch.Tensor, p: float | torch.Tensor
) -> torch.Tensor:
    """Return Kraus operators for dephasing followed by erasure.

    Use a fixed q and vary p for continuation. Inputs are converted to
    float64, preserving existing tensor gradients. Passing floats does not
    enable gradient tracking. Use interior probabilities for derivatives.

    Args:
        q: Erasure probability in [0, 1], supplied as a float or a real
            scalar tensor of shape (). Converted to the same device as p.
        p: Dephasing probability in [0, 1], supplied as a float or a real
            scalar tensor of shape (). For differentiation, supply a
            tensor with requires_grad=True.

    Returns:
        Four complex128 Kraus matrices with shape (4, 3, 2).
        Output rows use the basis |0>, |1>, |e>; input columns use |0>, |1>.
        The output follows p's device, or uses CPU when p is a float.
    """
    p = torch.as_tensor(p, dtype=torch.float64)
    q = torch.as_tensor(q, dtype=torch.float64, device=p.device)

    operators = torch.tensor([
        [[1, 0],
         [0, 1],
         [0, 0]],  # Identity on the non-erased output.

        [[1, 0],
         [0, -1],
         [0, 0]],  # Z on the non-erased output.

        [[0, 0],
         [0, 0],
         [1, 0]],  # |e><0|

        [[0, 0],
         [0, 0],
         [0, 1]],  # |e><1|
    ], dtype=torch.complex128, device=p.device)

    weights = torch.stack(((1 - q) * (1 - p), (1 - q) * p, q, q))
    return operators * weights.sqrt()[:, None, None]


KRAUS_FUNCTIONS = {
    "getDepolKraus": getDepolKraus,
    "getDepolKraus_alt": depolarizingKraus,
    "getTwoPKraus": getTwoPKraus,
    "getIndepKraus": getIndepKraus,
    "getGADKraus": getGADKraus,
    "getDephrasureKraus": getDephrasureKraus,
}
CHANNEL_KRAUS = {
    "Depol": getDepolKraus,
    "TwoPauli": getTwoPKraus,
    "IndepXZ": getIndepKraus,
    "GAD": getGADKraus,
    "Dephrasure": getDephrasureKraus,
}


def kraus_name(factory: str | Callable) -> str:
    """Return a registered channel-constructor name for a portable config.

    Accept a KRAUS_FUNCTIONS name or the function itself. Register custom
    p-only callables in that dictionary before construction and loading.
    Unregistered values raise ValueError rather than saving Python objects.
    """
    if isinstance(factory, str) and factory in KRAUS_FUNCTIONS:
        return factory
    for name, function in KRAUS_FUNCTIONS.items():
        if factory is function:
            return name
    raise ValueError(f"Unknown Kraus constructor {factory!r}; register it in KRAUS_FUNCTIONS.")


def getChannelKraus(config: dict) -> torch.Tensor:
    """Build the current channel from a model's problemConfig, preserving p's graph.

    config supplies channelType and scalar p (float or Torch tensor). GAD also
    supplies fixed N; Dephrasure supplies fixed q. Optional kraus_at_p overrides
    channelType with a registered function name or a callable. The built-in
    GAD/Dephrasure constructors receive (N, p)/(q, p); other callables receive p.
    Return single-use Kraus matrices [operators, output dimension, input dimension].
    """
    factory = config.get("kraus_at_p")
    if factory is None:
        factory = CHANNEL_KRAUS[config["channelType"]]
    elif isinstance(factory, str):
        factory = KRAUS_FUNCTIONS[kraus_name(factory)]
    if factory is getGADKraus:
        return factory(config["N"], config["p"])
    if factory is getDephrasureKraus:
        return factory(config["q"], config["p"])
    return factory(config["p"])
