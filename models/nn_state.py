import torch

import qucumber.utils.unitaries as unitaries
from qucumber.nn_states import ComplexWaveFunction
import qucumber

from utils.algebra import inputLabels
from utils.channels import getDepolKraus

class Model():
    def __init__(self, problemConfig):
        # Should this be deep copy?
        self.problemConfig = problemConfig

        # TODO allow for Schmidt
        self.labels =  inputLabels(m = problemConfig['m'],          n = problemConfig['n'],
                                   dR = problemConfig.get('dR', 2), dA = problemConfig.get('dA', 2),
                                   encoding = problemConfig['encoding'])

        if problemConfig['modelType'] == 'RBM':
            # Using Qucumber
            unitary_dict = unitaries.create_dict()

            self.nv = self.labels.shape[-1]
            self.model = ComplexWaveFunction(
                num_visible = self.nv, num_hidden = problemConfig['nh'], 
                unitary_dict = unitary_dict, gpu = False # TODO ,maybe this should be config as well
            )
            # References to the actual tensors, ordered amplitude then phase.
            self.params = [
                parameter
                for name in self.model.networks
                for parameter in getattr(self.model, name).parameters()
            ]
        else:
            raise("Only RBM implemented for now")

        self.num_parameters = sum(parameter.numel() for parameter in self.params)
        return

    def getState(self):
        # IS THIS COMPATIBLE WITH BEE?
        if self.problemConfig['modelType'] == 'RBM':
            output = self.model.psi(self.labels)
            outputs_as_complex = torch.view_as_complex( output.permute((1, 2, 0) ).contiguous() )
            psi_RA = outputs_as_complex / torch.linalg.norm(outputs_as_complex)
            return psi_RA
        
        else:
            raise("Only RBM implemented for now")

    @torch.no_grad()
    def shiftParam(self, position):
        """Add a displacement to self.params in list order, using Torch.

        Each model type supplies its parameter references during initialization.
        Any input shape with the correct total number of elements is accepted.
        Updates are in place; repeated calls accumulate.
        """
        position = torch.as_tensor(
            position, dtype=self.params[0].dtype, device=self.params[0].device
        ).reshape(-1)
        expected = sum(parameter.numel() for parameter in self.params)
        if position.numel() != expected:
            raise ValueError(f"Expected {expected} displacement values, got {position.numel()}.")
        if not torch.isfinite(position).all():
            raise ValueError("Parameter displacements must contain only finite values.")

        offset = 0
        for parameter in self.params:
            size = parameter.numel()
            parameter.add_(position[offset:offset + size].reshape_as(parameter))
            offset += size
