import torch
try:
    from .algebra import *
except ImportError:  # Support imports from notebooks started inside utils/.
    from algebra import *


def vonNeumannEntropy(rho : torch.Tensor) -> torch.Tensor:
    """
        computes the von Neumann entropy of a density matrix.

        Arguement:
            rho     : torch.Tensor of shape [dA, dA]
                      Assumes Hermiotian and PSD
        
        Returns:    torch.Tensor
                        The von Neumann entropy base 2.
    """
    rho = (rho + rho.conj().T) / 2                          # [dA, dA]
    eigenvalues = torch.linalg.eigvalsh(rho).clamp(min=0)   # [dA]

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