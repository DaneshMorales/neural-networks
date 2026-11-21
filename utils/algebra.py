import torch
import itertools


def applyChannel_toPure(rho_RA : torch.Tensor,
                        K      : torch.Tensor,
                        n      : int ) -> torch.Tensor:
    """
        applies n-tensor powers of the channel defined by Kraus operators K to
         the bi-partide state rho_RA on R^otimes n and A^otimes n.
         Computed channel output is then given as density matrix.

        Arguements:
            rho_RA : torch.Tensor of shape [dR ** m, dA ** n]
                        The input bipartide tensor power states 
                         on R^otimes m and A^otimes n.
            K      : torch.Tensor of shape [r, dB, dA]
                        The Kraus operators on a single A->B.
            n      : int
                        The qudit count on the A system, where channel is applied.

        Returns    : torch.Tensor [dR ** m, dR ** m, dB ** n, dB ** n]
                        The channel output of (id_R otimes N^otimes n)(rho_RA)
    """
    ...


def partialTrace(rho_RA : torch.Tensor) -> torch.Tensor:
    """
        traces out the first system of the given density matrix.
         The bipartide density matrix is treated as [dR, dR, dA, dA],
         and traces the first system.
        
        Arguement:
            rho_RA : torch.Tensor of shape [dR, dR, dA, dA]
        
        Returns    : torch.Tensor [dA, dA]
    """
    ...


def mergeTensor(rho_RA : torch.Tensor) -> torch.Tensor:
    """
        merges bipartide density matrix of shape [dR, dR, dA, dA]
         to a single density matrix of shape [dR * dA, dR * dA]
        
        Arguement:
            rho_RA : torch.Tensor of shape [dR, dR, dA, dA]
        
        Returns    : torch.Tensor of shape [dR * dA, dR * dA]
    """
    ...



def inputLabels(m   : int,
                n   : int, 
                dR  : int = 2,
                dA  : int = 2) -> torch.Tensor:
    """
        computes the full list of qudit bitstrings.
        computes every qudit string for standard basis for R^otimes m A^otimes n.
        The outputs are stored as 3d tensor of shape [dR**m, dA**n, n+m]
         so that functiion f(dit-string) -> coefficients can easily be applied to
         last axis to yield the channel input state psi of shape [dR**m, dA**n]
        
        Arguements:
            m   : int
                 Reference qudit count.
            n   : int
                 Input qudit count.
            dR  : int   = 2
                 Reference qudit size. Qubit by default.
            dA  : int   = 2
                 Input qudit size. Qubit by default.
        
        Returns : torch.Tensor [dR ** m, dA ** n, n + m]
                 The qudit string corresponding to each R^otimes n A^otimes n basis.
                 The index [i, j, :] holds qudit-string for \i>_R\j>_A standard basis.
    """
def inputLabels(m   : int,
                n   : int, 
                dR  : int = 2,
                dA  : int = 2) -> torch.Tensor:
    """
        computes the full list of qudit bitstrings.

        TODO clean up wording.
            [dR ** m, dA ** n] matrix of int string tuple of length (n + m)
    """
    dA_labels = itertools.product(list(range(dA)), repeat = n)
    dR_labels = itertools.product(list(range(dR)), repeat = m)
    dRdA_labels = (itertools.product(dR_labels, [list(dA_labels)]))
    # currently, is list of (R_labels, every A_label list)
    # The next line adds each R_label to A_labels to form 3d list ready for torch tensor
    dRdA_labels = [[ list(prex + sec) for sec in sec_list] for (prex, sec_list) in dRdA_labels]

    return torch.tensor(dRdA_labels, dtype = torch.int16)
