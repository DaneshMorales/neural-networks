"""Neural-state wrapper and in-place operations on its parameter references."""
import torch
from copy import deepcopy

import qucumber.utils.unitaries as unitaries
from qucumber.nn_states import ComplexWaveFunction, PositiveWaveFunction

from utils.algebra import inputLabels
from utils import ff_state
from utils.channels import KRAUS_FUNCTIONS, kraus_name

class Model():
    """Construct a neural quantum state from a problem configuration.

    The current constructor supports QuCumber RBM and FF models in the raw and
    Schmidt bases. FF also supports the symmetric basis. Parameter operations
    are generic: a future model type supplies its own self.params.

    Attributes:
        problemConfig: Independent config; RBM modelSpec contains nh, and FF
            layer activations use names. kraus_at_p is callable when supplied.
            Use getConfig() for the serializable construction config.
        labels: Encoded basis labels of shape [dR**m, dA**n, encoding_width].
            This is the raw basis. Schmidt labels have shape [dA**n, encoding_width],
            with one label per matching reference and system string. Symmetric FF
            labels store the reference bits and the system Hamming weight.
        model: Underlying neural model (a QuCumber ComplexWaveFunction for raw RBM,
            a PositiveWaveFunction for Schmidt RBM, or a feed-forward network for FF).
        nv: Label width: RBM visible-node count or FF input width.
        params: Actual parameter objects: amplitude-then-phase order for raw
            RBM, or module.parameters() order for FF and Schmidt RBM.
        num_parameters: Total scalar parameter count computed at construction.
        parameterModules: Torch module roots for graph-preserving replacement.
        parameterNames: Names aligned with params, used for gradient plot labels.
    """

    def __init__(self, problemConfig):
        """Build the neural model from problemConfig.

        problemConfig = {
            m: int,                              # Reference-qudit count.
            n: int,                              # Input-qudit/channel-use count.
            dR: int = 2,                         # Reference-qudit dimension.
            dA: int = 2,                         # Input-qudit dimension.
            basisType: "raw" | "schmidt" | "symmetric",  # Defaults to raw.
            encoding: "d-ary" | "one-hot" | "bitstring",
            p: float | tuple[float, ...],         # Channel error parameter(s).
            channelType: "Depol" | "TwoPauli" | "IndepXZ" | "GAD" | ...,
            kraus_at_p: Callable | str,           # Optional registered constructor.
            objective_units: "bits" | "bits/use", # Runner setting; defaults to bits.
            modelType: "FF" | "RBM",
            modelSpec: dict,                      # RBM hidden count or FF layers.
        }

        RBM modelSpec is {"nh": positive_int}; raw and Schmidt are supported.
        Legacy nh is accepted when modelSpec is absent/None. Equal counts are
        accepted; conflicting counts raise ValueError. A missing, boolean, float,
        or nonpositive selected count raises ValueError; only Python int is accepted.
        FF modelSpec is {
            "hidden_layers": [(width, activation), ...],
            "readout": "polar" | "cartesian",  # Raw/symmetric; default polar.
            "seed": int | None,                # Optional initialization seed.
        }
        Widths are positive integers. Activations accept registered strings or
        factories: Cosine, torch.nn.Tanh, ReLU, Sigmoid, Identity. See
        utils.ff_state.ACTIVATIONS for adding a zero-argument module factory.
        JSON uses [width, "Cosine"] pairs. Empty hidden_layers gives a linear
        readout. Schmidt FF requires m=n, dR=dA and readout="log-real" or None.
        A bare list of layer pairs remains accepted as the legacy modelSpec.

        The config is deep-copied. FF activations are stored as registered names.
        Optional kraus_at_p accepts a function or its registered name, and is
        callable on the live model. getConfig() exports names for JSON/checkpoint
        loading. Built-in channel functions live in utils.channels.KRAUS_FUNCTIONS.
        This class does not construct the channel or select objective units;
        ci_rate(model) returns bits/use, while Runner also supports block bits.
        """
        self.problemConfig = deepcopy(problemConfig)
        problemConfig = self.problemConfig
        if problemConfig.get('kraus_at_p') is not None:
            problemConfig['kraus_at_p'] = KRAUS_FUNCTIONS[
                kraus_name(problemConfig['kraus_at_p'])
            ]
        basis = problemConfig.get('basisType', 'raw')
        m, n = problemConfig['m'], problemConfig['n']
        dR, dA = problemConfig.get('dR', 2), problemConfig.get('dA', 2)
        if basis == 'raw':
            self.labels = inputLabels(m, n, dR, dA, problemConfig['encoding'])
        elif basis == 'symmetric':
            if problemConfig['modelType'] != 'FF' or (dR, dA) != (2, 2):
                raise ValueError('Symmetric labels require a qubit FF model.')
            self.labels = ff_state.ff_labels(n, m, state_structure=basis, encoding=problemConfig['encoding'])
        elif basis == 'schmidt':
            if m != n or dR != dA:
                raise ValueError('Schmidt labels require matching reference and system registers.')
            # Each system string labels one matching pair |a>_R |a>_A.
            self.labels = inputLabels(0, n, dR, dA, problemConfig['encoding'])[0]
        else:
            raise ValueError(f"Unknown basisType {basis!r}. Choose 'raw', 'schmidt', or 'symmetric'.")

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
            if basis == 'schmidt':
                self.model = PositiveWaveFunction(num_visible=self.nv, num_hidden=nh, gpu=False)
            else:
                self.model = ComplexWaveFunction(
                    num_visible = self.nv, num_hidden = nh,
                    unitary_dict = unitary_dict, gpu = False # TODO ,maybe this should be config as well
                )
            self.parameterModules = [getattr(self.model, name) for name in self.model.networks]
            # References to the actual tensors, ordered amplitude then phase.
            self.params = [
                parameter
                for name in self.model.networks
                for parameter in getattr(self.model, name).parameters()
            ]
            self.parameterNames = [
                f'{network}.{name}'
                for network in self.model.networks
                for name, _ in getattr(self.model, network).named_parameters()
            ]

        elif problemConfig['modelType'] == 'FF':
            spec = problemConfig['modelSpec']
            if isinstance(spec, (list, tuple)):
                spec = {'hidden_layers': spec}
            spec = {
                **spec,
                'hidden_layers': [
                    (width, ff_state.activation_name(activation))
                    for width, activation in spec['hidden_layers']
                ],
            }
            self.nv = self.labels.shape[-1]
            self.model = ff_state.make_ff(self.nv, state_structure=basis, **spec)
            self.problemConfig['modelSpec'] = {**spec, 'readout': self.model.readout}
            self.parameterModules = [self.model]
            self.params = list(self.model.parameters())
            self.parameterNames = [name for name, _ in self.model.named_parameters()]

        else:
            raise ValueError("modelType must be 'RBM' or 'FF'.")

        self.num_parameters = sum(parameter.numel() for parameter in self.params)
        return

    def getState(self):
        """Return current normalized complex amplitudes, shape [dR**m, dA**n].

        Evaluate the saved basis labels using current parameters and divide by the
        global amplitude norm. This returns a pure-state amplitude tensor, not a
        density matrix or a CI value. An unknown modelType raises ValueError.
        Numerical overflow/invalid normalization is not checked; nonfinite values
        and underlying model exceptions are not intercepted by this wrapper.
        """
        if self.problemConfig['modelType'] == 'RBM':
            output = self.model.psi(self.labels)
            if self.problemConfig.get('basisType') == 'schmidt':
                output = torch.diag_embed(output)
            outputs_as_complex = torch.view_as_complex( output.permute((1, 2, 0) ).contiguous() )
            psi_RA = outputs_as_complex / torch.linalg.norm(outputs_as_complex)
            return psi_RA

        if self.problemConfig['modelType'] == 'FF':
            return ff_state.getState(self.model, self.labels)

        else:
            raise ValueError("modelType must be 'RBM' or 'FF'.")

    def getConfig(self) -> dict:
        """Return an independent construction config with registered function names.

        Use this config for JSON or tensor-only checkpoints. Activations already
        use names; kraus_at_p is converted from its live callable to a registered
        name. Ordinary numeric/string config fields are preserved. Model weights
        are separate and must be saved from getParams().
        """
        config = deepcopy(self.problemConfig)
        if config.get('kraus_at_p') is not None:
            config['kraus_at_p'] = kraus_name(config['kraus_at_p'])
        return config

    def getParams(self):
        """Return self.params itself, containing live parameter references.

        In-place tensor updates affect the underlying model. Do not replace or
        reorder entries in the returned list: its order defines how setParams()
        and shiftParam() split flat vectors. No tensors are copied or flattened.
        Backpropagation through updates replaces the registered references each
        step; reacquire this list for current tensors. Normal Adam preserves them.
        """
        return self.params

    def replaceParams(self, parameters):
        """Install tensor references while preserving their autograd history.

        Used for backpropagation through optimizer updates. Each model type
        supplies parameterModules (its Torch module roots) during initialization.
        Rebind all registered aliases of selected parameters, then replace params.
        Unlike setParams(), this changes tensor identities and preserves graphs.

        Require the same count, shapes, dtypes/devices and unique tensor refs.
        Validate every slot before mutation. Return None. Wrapping a tracked
        tensor in nn.Parameter would detach it, so use the module's registration
        dictionary directly, as graph-preserving functional evaluation does.
        """
        parameters = list(parameters)
        if (len(parameters) != len(self.params)
                or len({id(p) for p in parameters}) != len(parameters)):
            raise ValueError('Replacement parameters must have the same count and unique references.')
        for old, new in zip(self.params, parameters):
            if (not isinstance(new, torch.Tensor) or new.shape != old.shape
                    or new.dtype != old.dtype or new.device != old.device):
                raise ValueError('Replacement parameters must match tensor shapes, dtypes, and devices.')
        replacements = {id(old): new for old, new in zip(self.params, parameters)}
        slots = []
        for root in self.parameterModules:
            for module in root.modules():
                for name, value in module._parameters.items():
                    if id(value) in replacements:
                        slots.append((module, name, replacements[id(value)]))
        found = {id(value) for _, _, value in slots}
        if found != {id(p) for p in parameters}:
            raise ValueError('Every selected parameter must be registered in parameterModules.')
        for module, name, value in slots:
            module._parameters[name] = value
        self.params = parameters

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
