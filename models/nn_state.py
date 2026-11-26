"""Neural-state wrapper and in-place operations on its parameter references."""
import torch
from copy import deepcopy

import qucumber.utils.unitaries as unitaries
from qucumber.nn_states import ComplexWaveFunction

from utils.algebra import inputLabels

class Model():
    """Construct a neural quantum state from a problem configuration.

    The current constructor supports raw-basis QuCumber RBM only. Parameter
    operations are generic: a future model type supplies its own self.params.

    Attributes:
        problemConfig: Deep copy of the input config; RBM modelSpec contains nh.
        labels: Encoded basis labels of shape [dR**m, dA**n, encoding_width].
        model: Underlying neural model (currently a QuCumber ComplexWaveFunction).
        nv: RBM visible-node count, equal to encoding_width.
        params: Actual parameter objects, in amplitude-then-phase network order.
            Within each network, order follows that network's parameters().
        num_parameters: Total scalar parameter count computed at construction.
    """

    def __init__(self, problemConfig):
        """Build the neural model from problemConfig.

        problemConfig = {
            m: int,                              # Reference-qudit count.
            n: int,                              # Input-qudit/channel-use count.
            dR: int = 2,                         # Reference-qudit dimension.
            dA: int = 2,                         # Input-qudit dimension.
            basisType: "raw" | "schmidt",          # Defaults to raw.
            encoding: "d-ary" | "one-hot" | "bitstring",
            p: float | tuple[float, ...],         # Channel error parameter(s).
            channelType: "Depol" | "TwoPauli" | "IndepXZ" | "GAD" | ...,
            modelType: "FF" | "RBM",
            modelSpec: Any,                       # FF layers or RBM hidden count.
        }

        Currently supports raw RBM, with modelSpec={"nh": positive_int}.
        Legacy nh is accepted when modelSpec is absent/None. Equal counts are
        accepted; conflicting counts raise ValueError. A missing, boolean, float,
        or nonpositive selected count raises ValueError; only Python int is accepted.
        The config is deep-copied. This class does not construct the channel.
        """
        self.problemConfig = deepcopy(problemConfig)
        problemConfig = self.problemConfig
        if problemConfig.get('basisType', 'raw') != 'raw':
            raise NotImplementedError('Only raw-basis state construction is implemented yet.')

        # TODO allow for Schmidt
        self.labels =  inputLabels(m = problemConfig['m'],          n = problemConfig['n'],
                                   dR = problemConfig.get('dR', 2), dA = problemConfig.get('dA', 2),
                                   encoding = problemConfig['encoding'])

        if problemConfig['modelType'] == 'RBM':
            modelSpec = problemConfig.get('modelSpec')
            if modelSpec is not None and (not isinstance(modelSpec, dict) or 'nh' not in modelSpec):
                raise ValueError('RBM modelSpec must be a dictionary containing nh.')
            nh = problemConfig.get('nh') if modelSpec is None else modelSpec['nh']
            if isinstance(nh, bool) or not isinstance(nh, int) or nh < 1:
                raise ValueError('RBM nh must be a positive integer.')
            if modelSpec is not None and 'nh' in problemConfig and problemConfig['nh'] != nh:
                raise ValueError('nh and modelSpec["nh"] disagree.')
            self.problemConfig['modelSpec'] = {'nh': nh}
            # Using Qucumber
            unitary_dict = unitaries.create_dict()

            self.nv = self.labels.shape[-1]
            self.model = ComplexWaveFunction(
                num_visible = self.nv, num_hidden = nh,
                unitary_dict = unitary_dict, gpu = False # TODO ,maybe this should be config as well
            )
            # References to the actual tensors, ordered amplitude then phase.
            self.params = [
                parameter
                for name in self.model.networks
                for parameter in getattr(self.model, name).parameters()
            ]
        else:
            raise NotImplementedError('Only the RBM model constructor is implemented yet.')

        self.num_parameters = sum(parameter.numel() for parameter in self.params)
        return

    def getState(self):
        """Return current normalized complex amplitudes, shape [dR**m, dA**n].

        Evaluate the saved basis labels using current parameters and divide by the
        global amplitude norm. This returns a pure-state amplitude tensor, not a
        density matrix or a CI value. A non-RBM modelType raises NotImplementedError.
        Numerical overflow/invalid normalization is not checked; nonfinite values
        and underlying model exceptions are not intercepted by this wrapper.
        """
        if self.problemConfig['modelType'] == 'RBM':
            output = self.model.psi(self.labels)
            outputs_as_complex = torch.view_as_complex( output.permute((1, 2, 0) ).contiguous() )
            psi_RA = outputs_as_complex / torch.linalg.norm(outputs_as_complex)
            return psi_RA
        
        else:
            raise NotImplementedError('Only the RBM state construction is implemented yet.')

    def getParams(self):
        """Return self.params itself, containing live parameter references.

        In-place tensor updates affect the underlying model. Do not replace or
        reorder entries in the returned list: its order defines how setParams()
        and shiftParam() split flat vectors. No tensors are copied or flattened.
        """
        return self.params

    def _positionTensor(self, position):
        """Return a finite, flat Torch vector matching the parameter count.

        Uses one torch.as_tensor conversion with the first parameter's dtype and
        device. Any input shape with the correct element count is accepted.
        self.params must be nonempty with a common dtype/device. Raises ValueError
        for a wrong count or nonfinite values, before any parameters are mutated.
        """
        position = torch.as_tensor(
            position, dtype=self.params[0].dtype, device=self.params[0].device
        ).reshape(-1)
        expected = sum(parameter.numel() for parameter in self.params)
        if position.numel() != expected:
            raise ValueError(f"Expected {expected} parameter values, got {position.numel()}.")
        if not torch.isfinite(position).all():
            raise ValueError('Parameter values must contain only finite values.')
        return position

    @torch.no_grad()
    def setParams(self, position):
        """Set absolute parameter values from a vector in self.params order.

        position is a tensor or array-like value with num_parameters elements;
        see _positionTensor for conversion and validation. Slices are reshaped
        and copied into the existing tensors without recording gradients.
        Parameter identity is preserved. Return None.
        """
        position = self._positionTensor(position)
        offset = 0
        for parameter in self.params:
            size = parameter.numel()
            parameter.copy_(position[offset:offset + size].reshape_as(parameter))
            offset += size

    @torch.no_grad()
    def shiftParam(self, position):
        """Add a displacement to self.params in list order, using Torch.

        Each model type supplies its parameter references during initialization.
        Any input shape with the correct total number of elements is accepted.
        See _positionTensor for dtype/device conversion and validation.
        Updates are in place without recording gradients; repeated calls
        accumulate. For absolute particle positions, use setParams() instead.
        Parameter identity is preserved. Return None.
        """
        position = self._positionTensor(position)
        offset = 0
        for parameter in self.params:
            size = parameter.numel()
            parameter.add_(position[offset:offset + size].reshape_as(parameter))
            offset += size
