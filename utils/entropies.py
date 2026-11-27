import torch
if __package__:
    from .algebra import *
else:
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


def ci_rate(psi_RA: torch.Tensor, kraus: torch.Tensor, n_qubits_sys: int) -> torch.Tensor:
    """Compute coherent information per channel use.

    Args:
        psi_RA: torch.Tensor Normalized quantum state [2**m, 2**n].
        kraus: torch.Tensor [k, 2, 2] for a qubit-to-qubit channel with k Kraus operators.
        n_qubits_sys: Number n of system qubits sent through the channel.
    Returns:
        torch.Tensor: A scalar tensor equal to (S(B) - S(RB)) / n.
    """
    # psi_RA: [2**m, 2**n], kraus: [k, 2, 2], n = n_qubits_sys

    rho_RB = applyChannel_toPure(psi_RA, kraus, n_qubits_sys)  # [2**m, 2**m, 2**n, 2**n]

    # Divide the total coherent information by the number of channel uses.
    return coherentInformation(rho_RB) / n_qubits_sys
