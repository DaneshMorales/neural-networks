"""CPU float64 feed-forward quantum codes for the companion notebook.

The wavefunction, Kraus operators and channel contractions follow the project's
ff_overnight model and physics modules. The historical depolarizing loss keeps
the contraction order of utils/danesh.ipynb. Each training function returns its
best weights and training history. Neither function writes to disk.
"""
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

def _entropy_bits(matrix: torch.Tensor) -> torch.Tensor:
    """Von Neumann entropy in bits; matches the branch's float64 cutoff."""
    eigenvalues = torch.linalg.eigvalsh((matrix + matrix.mH) * 0.5).clamp_min(0.0)
    return -(eigenvalues * eigenvalues.clamp_min(1e-14).log2()).sum()


class ProductChannel:
    """Cache a single-qubit channel for n independent uses on the system register."""

    def __init__(self, kraus: torch.Tensor, n: int):
        if n < 1 or kraus.ndim != 3 or kraus.shape[1:] != (2, 2):
            raise ValueError("Expected n >= 1 and qubit Kraus operators of shape [k, 2, 2].")
        self.n = n
        self.dimension = 2**n
        # S[(b,b'),(a,a')] maps each input density-matrix entry to its output.
        self.local = torch.einsum("kba,kdc->bdac", kraus, kraus.conj()).reshape(4, 4)
        # Group each system bit with its bra partner when applying the local channel.
        self.pair_axes = (0, n + 1, *(i for a in range(1, n + 1) for i in (a, a + n + 1)))
        self.matrix_axes = (0, *range(2, 2 + 2*n, 2), 1, *range(3, 2 + 2*n, 2))

    def __call__(self, psi_ra: torch.Tensor) -> torch.Tensor:
        """Return (S(B)-S(RB))/n for normalized pure-state amplitudes [dR, 2**n]."""
        if psi_ra.ndim != 2 or psi_ra.shape[1] != self.dimension:
            raise ValueError(f"Expected reference-first amplitudes [dR, {self.dimension}].")
        d_ref = psi_ra.shape[0]
        qubit_shape = (d_ref,) + (2,) * self.n
        ket = psi_ra.reshape(-1)
        rho = torch.outer(ket, ket.conj()).reshape(qubit_shape * 2)
        rho = rho.permute(self.pair_axes).reshape(d_ref, d_ref, *((4,) * self.n))
        for _ in range(self.n):
            # Contract the next qubit pair; the resulting output pair moves to the back.
            rho = torch.tensordot(rho, self.local, dims=([2], [1]))
        rb = rho.reshape(d_ref, d_ref, *((2,) * (2*self.n))).permute(self.matrix_axes)
        rb = rb.reshape(d_ref, self.dimension, d_ref, self.dimension)
        b = rb.diagonal(dim1=0, dim2=2).sum(dim=-1)
        joint_dim = d_ref * self.dimension
        return (_entropy_bits(b) - _entropy_bits(rb.reshape(joint_dim, joint_dim))) / self.n


class SchmidtProductChannel:
    """Exact CI for inputs sum_r c[r]|r,r> and GAD or depolarizing channels."""

    def __init__(self, kraus: torch.Tensor, n: int):
        qubit_channel = ProductChannel(kraus, n)
        self.n = n
        self.dimension = 2**n
        # Allowed local matrix elements pair equal reference/output bit flips.
        s = qubit_channel.local.reshape(2, 2, 2, 2)
        ix = torch.arange(2, device=kraus.device)
        b, d, r, t = torch.meshgrid(ix, ix, ix, ix, indexing="ij")
        if s[(b ^ r) != (d ^ t)].abs().max().item() > 1e-14:
            raise ValueError("This channel mixes the reference/output bit-flip sectors.")
        i, j = torch.meshgrid(ix, ix, indexing="ij")
        local_blocks = torch.stack([s[i ^ flip, j ^ flip, i, j] for flip in (0, 1)])
        local_transition = s[i, i, j, j].real

        # Sector x contains the joint basis pairs (r, r XOR x).
        blocks = local_blocks.new_ones(1, 1, 1)
        transition = local_transition.new_ones(1, 1)
        for _ in range(n):
            width = 2 * blocks.shape[0]
            blocks = torch.einsum("xrs,yij->xyrisj", blocks, local_blocks).reshape(width, width, width)
            transition = torch.kron(transition, local_transition)
        self.blocks = blocks
        self.transition = transition

    def __call__(self, psi_ra: torch.Tensor) -> torch.Tensor:
        """Score normalized Schmidt coefficients [d] or the diagonal state [d,d]."""
        if psi_ra.shape == (self.dimension, self.dimension):
            coeffs = psi_ra.diagonal()
            if not torch.equal(psi_ra, torch.diag(coeffs)):
                raise ValueError("Schmidt scoring requires exactly diagonal amplitudes.")
        elif psi_ra.shape == (self.dimension,):
            coeffs = psi_ra
        else:
            raise ValueError(f"Expected {self.dimension} Schmidt coefficients.")

        # The union of block spectra is the full RB spectrum, including multiplicities.
        blocks = self.blocks * (coeffs[:, None] * coeffs.conj()[None, :])
        rho_b = (self.transition @ coeffs.abs().square()).clamp_min(0.0)
        s_b = -(rho_b * rho_b.clamp_min(1e-14).log2()).sum()
        return (s_b - _entropy_bits(blocks)) / self.n


def make_kraus(cfg):
    dtype = torch.complex128
    if cfg["channel"] == "depol":
        p = cfg["p"]
        if not 0 <= p <= 4/3:
            raise ValueError("The depolarizing parameter must be in [0, 4/3].")
        paulis = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                               [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=dtype)
        prob = torch.tensor([1-3*p/4, p/4, p/4, p/4], dtype=torch.float64)
        return prob.sqrt()[:, None, None] * paulis
    if cfg["channel"] != "gad":
        raise ValueError("Choose the depol or gad qubit channel.")
    g, bath = cfg["gamma"], cfg["N"]
    if not (0 <= g <= 1 and 0 <= bath <= 1):
        raise ValueError("Both gamma and N must be in [0, 1].")
    q = (1-g)**0.5
    return torch.stack([
        (1-bath)**0.5 * torch.tensor([[1, 0], [0, q]], dtype=dtype),
        ((1-bath)*g)**0.5 * torch.tensor([[0, 1], [0, 0]], dtype=dtype),
        bath**0.5 * torch.tensor([[q, 0], [0, 1]], dtype=dtype),
        (bath*g)**0.5 * torch.tensor([[0, 0], [1, 0]], dtype=dtype),
    ])


class Cosine(nn.Module):
    def forward(self, value):
        return value.cos()


def bits(count):
    values = torch.arange(2**count)[:, None]
    return ((values >> torch.arange(count-1, -1, -1)) & 1).double()


class Wavefunction(nn.Sequential):
    """Evaluate the same FF on all reference-first labels, then normalize globally."""
    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg["readout"]
        self.ansatz = cfg["ansatz"]
        n, m = cfg["n"], cfg["m"]
        if cfg.get("encoding", "bitstring") not in ("bitstring", "d-ary"):
            raise ValueError("This experiment uses binary qubit labels (bitstring or d-ary).")
        if self.ansatz not in ("raw", "symmetric", "schmidt") or n < 1 or m < 0:
            raise ValueError("Check the ansatz and register sizes.")
        if self.ansatz == "schmidt" and (m != n or self.mode != "log-real"):
            raise ValueError("Schmidt runs require m=n and a log-real readout.")
        if self.ansatz != "schmidt" and self.mode not in ("polar", "cartesian"):
            raise ValueError("Choose a polar or Cartesian readout for a raw or symmetric FF.")
        system = bits(n)
        if self.ansatz == "schmidt":
            labels = system
        else:
            reference = bits(m)
            if self.ansatz == "symmetric":
                system = system.sum(-1, keepdim=True)
            labels = torch.cat((reference[:, None, :].expand(-1, 2**n, -1),
                                system[None, :, :].expand(2**m, -1, -1)), dim=-1)
        self.register_buffer("labels", labels, persistent=False)
        layers = {"cos": Cosine, "relu": nn.ReLU, "tanh": nn.Tanh}
        width = labels.shape[-1]
        torch.manual_seed(cfg["seed"])
        for units, activation in cfg["hidden"]:
            self.append(nn.Linear(width, units, dtype=torch.float64))
            self.append(layers[activation]())
            width = units
        self.append(nn.Linear(width, 1 if self.ansatz == "schmidt" else 2, dtype=torch.float64))
        with torch.no_grad():
            for param in self.parameters():
                param.mul_(cfg["init_scale"])

    def amplitudes(self):
        outputs = self(self.labels)
        if self.mode == "cartesian":
            a = torch.complex(outputs[..., 0], outputs[..., 1])
        else:
            logmag = outputs[..., 0]
            mag = torch.exp(logmag - logmag.max())
            if self.ansatz == "schmidt":
                a = mag.to(torch.complex128)
            else:
                a = torch.polar(mag, outputs[..., 1])
        norm = torch.linalg.vector_norm(a)
        if not torch.isfinite(norm) or norm == 0:
            raise FloatingPointError("FF has zero or nonfinite amplitude norm")
        return a / norm

    def state_ra(self):
        a = self.amplitudes()
        return a.diag() if self.ansatz == "schmidt" else a


def depol_product_rate(cfg, blocks):
    """Score each repetition block, then add the block coherent informations."""
    if sum(blocks) != cfg["n"]:
        raise ValueError("The repetition-block lengths must add up to n.")
    k = make_kraus(cfg)
    block_ci = 0.
    for length in blocks:
        psi = torch.zeros((2, 2**length), dtype=torch.complex128)
        psi[0, 0] = psi[1, -1] = 2**-.5
        block_ci += length * ProductChannel(k, length)(psi).item()
    return block_ci / cfg["n"]


def depol_historical_loss(net, cfg):
    """Reproduce the original Kraus contractions and entropy operation order."""
    n = cfg["n"]
    kraus = make_kraus(cfg)
    joint_kraus = kraus
    for _ in range(1, n):
        joint_kraus = torch.kron(joint_kraus, kraus)

    def entropy(matrix):
        values = torch.linalg.eigvalsh((matrix + matrix.mH) / 2).clamp_min(0)
        return -(values * torch.log2(values.clamp_min(1e-14))).sum()

    def loss():
        if cfg["ansatz"] == "schmidt":
            # The historical FF normalized the full diagonal matrix.
            logs = net(net.labels).squeeze(-1)
            diag = (logs - logs.max()).exp().diag()
            psi = torch.complex(diag, torch.zeros_like(diag))
            psi = psi / torch.linalg.vector_norm(psi)
        else:
            psi = net.state_ra()
        branches = torch.einsum("kba,ra->krb", joint_kraus, psi)
        density = torch.einsum("krb,ksc->rsbc", branches, branches.conj())
        output = torch.einsum("rrab->ab", density)
        joint = density.permute(0, 2, 1, 3).reshape(psi.numel(), psi.numel())
        return (entropy(joint) - entropy(output)) / n
    return loss


@torch.no_grad()
def depol_retrain(cfg, backend="historical"):
    """Run the original torch-pso optimizer and retain the highest-scoring FF."""
    from torch_pso import ParticleSwarmOptimizer
    from torch.nn.utils import parameters_to_vector

    net = Wavefunction(cfg)
    optimizer = ParticleSwarmOptimizer(net.parameters(), **cfg["swarm"])
    if backend == "historical":
        loss = depol_historical_loss(net, cfg)
    elif backend == "fast":
        scorer_cls = SchmidtProductChannel if cfg["ansatz"] == "schmidt" else ProductChannel
        evaluate = scorer_cls(make_kraus(cfg), cfg["n"])

        def loss():
            return -evaluate(net.state_ra())
    else:
        raise ValueError("Select 'historical' or 'fast' for DEPOL_TRAINING_SCORER.")

    rates = [-loss().item()]
    best_rate, best_step = rates[0], 0
    best_weights = parameters_to_vector(net.parameters()).detach().clone()
    for step in range(1, cfg["steps"] + 1):
        rate = -optimizer.step(loss).item()
        if not np.isfinite(rate):
            raise FloatingPointError(f"Invalid rate at update {step}")
        rates.append(rate)
        if rate > best_rate:
            best_rate, best_step = rate, step
            best_weights = parameters_to_vector(net.parameters()).detach().clone()
    return {"weights": best_weights.tolist(), "rate": best_rate,
            "best_step": best_step, "history": rates}


@torch.no_grad()
def depol_score_weights(cfg, weights):
    from torch.nn.utils import vector_to_parameters

    net = Wavefunction(cfg)
    theta = torch.tensor(weights, dtype=torch.float64)
    if theta.numel() != sum(p.numel() for p in net.parameters()):
        raise ValueError("The weights and network shapes differ. Select fresh training for an edited architecture.")
    vector_to_parameters(theta, net.parameters())
    psi = net.state_ra()
    return ProductChannel(make_kraus(cfg), cfg["n"])(psi).item(), psi


def gad_model(n, width, seed, *, ansatz="symmetric", init_scale=3.0):
    """A two-hidden-layer Cartesian FF with native labels from the shared model."""
    config = dict(n=n, m=1 if ansatz == "symmetric" else n, seed=seed, ansatz=ansatz,
                  hidden=[[width, "cos"], [width, "tanh"]], readout="cartesian",
                  init_scale=init_scale)
    with torch.random.fork_rng(devices=[]):
        return Wavefunction(config)


def gad_channel(n, N, gamma):
    config = dict(channel="gad", n=n, N=N, gamma=gamma)
    return ProductChannel(make_kraus(config), n)


def gad_train(n, N, gamma, width, seed, *, steps=300, lr=0.02, init_scale=3.0,
              betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    """Train from seeded random weights, including step zero when selecting the best."""
    if steps < 0 or width < 1:
        raise ValueError("Use a positive width and a nonnegative update count.")
    model = gad_model(n, width, seed, init_scale=init_scale)
    score = gad_channel(n, N, gamma)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=betas,
                                 eps=eps, weight_decay=weight_decay)
    history = []
    best_rate = float("-inf")
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        rate = score(model.state_ra())
        value = float(rate.detach())
        if not np.isfinite(value):
            raise FloatingPointError(f"Nonfinite rate at update {step}")
        history.append(value)
        if value > best_rate:
            best_rate, best_step = value, step
            best_weights = parameters_to_vector(model.parameters()).detach().clone()
        if step < steps:
            (-rate).backward()
            optimizer.step()
    return dict(n=n, N=N, gamma=gamma, width=width, seed=seed, best_rate=best_rate,
                best_step=best_step, weights=best_weights, history=history)
