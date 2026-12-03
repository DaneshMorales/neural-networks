import torch
from .algebra import *


def vonNeumannEntropy(rho: torch.Tensor) -> torch.Tensor:
    """Return a density matrix's von Neumann entropy in bits.

    Hermiticity is enforced before solving. If Torch's lower-triangle solve
    fails, retry the upper triangle of the same matrix without perturbing it.
    A second solver failure propagates to the caller.

    Args:
        rho: Real or complex Torch tensor of shape (d, d), representing a
            Hermitian positive semidefinite matrix with unit trace.

    Returns:
        A real scalar tensor, preserving the autograd graph to rho. Small
        negative eigenvalues are clipped to zero; logarithms use a 1e-14 floor.

    """
    rho = (rho + rho.conj().T) / 2
    try:
        eigenvalues = torch.linalg.eigvalsh(rho)
    except torch.linalg.LinAlgError:
        # The lower-triangle solve can fail on valid matrices during autograd.
        eigenvalues = torch.linalg.eigvalsh(rho, UPLO='U')
    eigenvalues = eigenvalues.clamp(min=0)

    return -(eigenvalues * torch.log2(eigenvalues.clamp(min=1e-14))).sum()


def coherentInformation(rho_RB : torch.Tensor) -> torch.Tensor:
    """
        computes the coherent information S(B) - S(RB) of the bipartide input
         on RB. Treates the second system as the reciever system.

        Arguement: 
            rho_RB : torch.Tensor of shape [dR, dR, dB, dB]
                        Bipartide density matrix on RB
        
        Returns    : torch.Tensor
                        CI computed by S(B) - S(RB)
    """
    rho_B = partialTrace(rho_RB)            # [dB, dB]
    rho_RB2 = mergeTensor(rho_RB)     # [dR * dB, dR * dB]

    return vonNeumannEntropy(rho_B) - vonNeumannEntropy(rho_RB2)
