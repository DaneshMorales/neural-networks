from math import log2

import torch
from .algebra import *
from .channels import getChannelKraus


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
        psi_RA: Normalized quantum pure state [2**m, 2**n], or a Model exposing
            getState() and problemConfig. For a Model, getChannelKraus reads
            channelType/p and optional N/q/kraus_at_p from its config.
        kraus: Single-use Kraus operators [k, dB, 2], required for tensor input.
    Returns:
        A scalar equal to (S(B) - S(RB)) / n.
    """

    if kraus is None:
        if isinstance(psi_RA, torch.Tensor):

            raise TypeError("Missing Kraus operators.")
        model = psi_RA
        config = model.problemConfig
        kraus = getChannelKraus(config)
        psi_RA = model.getState()

    system_dim = psi_RA.shape[1] ## Extract 2**n
    
    n = int(log2(system_dim)) ## Retrieve n

    rho_RB = applyChannel_toPure(psi_RA, kraus, n)
    return coherentInformation(rho_RB) / n # Return coherent info per channel use
