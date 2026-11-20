import torch

def vonNeumannEntropy(rho : torch.Tensor) -> torch.Tensor:
    """
        computes the von Neumann entropy of a density matrix.

        Arguement:
            rho     : torch.Tensor of shape [dA, dA]
                        Assumes Hermiotian and PSD
        
        Returns:    torch.Tensor
                        The von Neumann entropy base 2.
    """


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
    ...