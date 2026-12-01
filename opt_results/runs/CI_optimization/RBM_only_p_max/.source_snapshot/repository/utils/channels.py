import torch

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
