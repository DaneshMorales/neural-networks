import torch

import qucumber.utils.unitaries as unitaries

from qucumber.nn_states import ComplexWaveFunction
import qucumber

def getState(nn_state : qucumber.ComplexWaveFunction, labels : torch.Tensor) -> torch.Tensor:
    """
        returns bipartide pure R^m A^n state as [dR ** m, dA ** n] complex tensor.

        Arguements:
            nn_state    : qucumber.ComplexWaveFunction
                RBM model with nv = encoding_size visible layers
            labels      : torch.Tensor  [dR ** m, dA ** n, nv]
                label encodings for each standard basis.
                Generated from utils.algebra.inputLabels
        
        Returns :   torch.Tensor [dR ** m, dA ** n]
            complex coefficients for pure state associated with the nn_state
    
    """
    output = nn_state.psi(labels)
    outputs_as_complex = torch.view_as_complex( output.permute((1, 2, 0)).contiguous() )
    psi_RA = outputs_as_complex / torch.linalg.norm(outputs_as_complex)
    return psi_RA


def test_simpleRBM(labels, nh): # TODO change to nv
    unitary_dict = unitaries.create_dict()
    nv = labels.shape[-1]
    nn_state = ComplexWaveFunction(
        num_visible=nv, num_hidden=nh, unitary_dict=unitary_dict, gpu=False
    )

    return nn_state