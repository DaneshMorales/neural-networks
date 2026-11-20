import torch

def tensorPower(A: torch.Tensor,
                n: int) -> torch.Tensor:
    """Compute the n-fold tensor (Kronecker) power of A,
       i.e. torch.kron applied to n copies of A.

    Args:
        A:      Tensor of any shape [dim_0, dim_1, ...]. For a stack of matrices
                [k, d, d], the result stacks every n-fold product of them.
        n:      Number of factors (at least 1).

    Returns:
        A_n:    Tensor of shape [dim_0**n, dim_1**n, ...].
    """
    if n == 1:
        return A
    return torch.kron(tensorPower(A, n-1), A)

def applyChannel_toPure(psi_RA : torch.Tensor,
                        K      : torch.Tensor,
                        n      : int ) -> torch.Tensor:
    """
        applies n-tensor powers of the channel defined by Kraus operators K to
         the bi-partide state psi_RA on R^otimes n and A^otimes n.
         Computed channel output is then given as density matrix.

        Arguements:
            psi_RA : torch.Tensor of shape [dR ** m, dA ** n]
                        The input bipartite tensor power states 
                        on R^otimes m and A^otimes n.
            K      : torch.Tensor of shape [r, dB, dA]
                        The Kraus operators on a single A->B.
            n      : int
                        The qudit count on the A system, where channel is applied.

        Returns    : torch.Tensor [dR ** m, dR ** m, dB ** n, dB ** n]
                        The channel output of (id_R otimes N^{\otimes n})(psi_RA)
    """

    joint_kraus = tensorPower(K, n)     # [r ** n, dB ** n, dA ** n]

    # 1. Apply each joint Kraus operator to the A index of psi_RA.
    branches = torch.einsum("kba,ra->krb", joint_kraus, psi_RA)  # [r ** n, dR ** m, dB ** n]

    # 2. Sum the outer products of the branches over the Kraus index k.
    rho_RB = torch.einsum("krb,ksc->rsbc", branches, branches.conj()) # [dR ** m, dR ** m, dB ** n, dB ** n]
    return rho_RB


def partialTrace(rho_RA : torch.Tensor) -> torch.Tensor:
    """
        traces out the first system of the given density matrix.
         The bipartide density matrix is treated as [dR, dR, dA, dA],
         and traces the first system.
        
        Arguement:
            rho_RA : torch.Tensor of shape [dR, dR, dA, dA]
        
        Returns    : torch.Tensor [dA, dA]
    """
    # The repeated index r sets R row = R col and sums over it: the trace over R.
    return torch.einsum("rrab->ab", rho_RA)


def mergeTensor(rho_RA : torch.Tensor) -> torch.Tensor:
    """
        merges bipartide density matrix of shape [dR, dR, dA, dA]
         to a single density matrix of shape [dR * dA, dR * dA]
        
        Arguement:
            rho_RA : torch.Tensor of shape [dR, dR, dA, dA]
        
        Returns    : torch.Tensor of shape [dR * dA, dR * dA]
    """
    dR = rho_RA.shape[0]
    dA = rho_RA.shape[2]

    rho_RA = torch.permute(rho_RA, (0,2,1,3))  # [dR, dA, dR, dA] 
    rho_RA = rho_RA.reshape(dR*dA, dR*dA)      # [dR * dA, dR * dA]

    return rho_RA

