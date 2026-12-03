from math import log2

import torch

from utils.algebra import applyChannel_toPure, mergeTensor, partialTrace


def vonNeumannEntropy(rho : torch.Tensor) -> torch.Tensor:
    """
        computes the von Neumann entropy of a density matrix.

        Argument:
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

        Argument: 
            rho_RB : torch.Tensor of shape [dR, dR, dB, dB]
                        Bipartide density matrix on RB
        
        Returns    : torch.Tensor
                        CI computed by S(B) - S(RB)
    """
    rho_B = partialTrace(rho_RB)            # [dB, dB]
    rho_RB2 = mergeTensor(rho_RB)     # [dR * dB, dR * dB]

    return vonNeumannEntropy(rho_B) - vonNeumannEntropy(rho_RB2)


def ci_rate(psi_RA, kraus: torch.Tensor | None = None) -> torch.Tensor:
    """Compute coherent information in bits per channel use.

    Arguments:
        psi_RA: Normalized quantum pure state [2**m, 2**n]
        kraus: Single qubit Kraus operators of shape [k, 2, 2].
    Returns:
        A scalar equal to (S(B) - S(RB)) / n.
    """

    if kraus is None:
        if isinstance(psi_RA, torch.Tensor):

            raise TypeError("Missing Kraus operators.")
        model = psi_RA
        config = model.problemConfig
        kraus = config["kraus_at_p"](config["p"])
        psi_RA = model.getState()

    system_dim = psi_RA.shape[1] ## Extract 2**n
    
    n = int(log2(system_dim)) ## Retrieve n

    rho_RB = applyChannel_toPure(psi_RA, kraus, n)
    return coherentInformation(rho_RB) / n # Return coherent info per channel use
