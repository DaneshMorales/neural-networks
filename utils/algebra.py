import torch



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