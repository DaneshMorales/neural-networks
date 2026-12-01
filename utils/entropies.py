from math import log2

import torch

from utils.algebra import applyChannel_toPure, mergeTensor, partialTrace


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


def ci_rate(psi_RA: torch.Tensor, kraus: torch.Tensor, n_qubits_sys: int | None = None) -> torch.Tensor:
    """Compute coherent information per channel use.

    Args:
        psi_RA: Normalized state with reference rows and 2**n system columns.
        kraus: Single-use qubit channel operators of shape [k, 2, 2].
        n_qubits_sys: Optional count for compatibility with existing callers.
            When supplied, it must match the count inferred from the system width.
    Returns:
        A scalar tensor equal to (S(B) - S(RB)) / n.
    """
    if psi_RA.ndim != 2:
        raise ValueError("Expected a state matrix with reference rows and system columns.")
    system_dim = psi_RA.shape[1]
    if system_dim < 2:
        raise ValueError("At least two system columns are required for one channel use.")
    n = int(log2(system_dim))
    if 2**n != system_dim:
        raise ValueError(f"Expected 2**n system columns for n >= 1, got {system_dim}.")
    if n_qubits_sys is not None and n_qubits_sys != n:
        raise ValueError(f"State has {system_dim} system columns ({n} qubits), got n_qubits_sys={n_qubits_sys}.")

    rho_RB = applyChannel_toPure(psi_RA, kraus, n)
    return coherentInformation(rho_RB) / n
