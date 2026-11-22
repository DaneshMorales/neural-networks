import torch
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
  return getPauliKraus(torch.stack(((1 - 2*p), p, 0, p)))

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
