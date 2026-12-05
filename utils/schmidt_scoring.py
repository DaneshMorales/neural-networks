"""Coherent information per use for normalized reference-by-system amplitude matrices.

Adapted from danesh/core_experiments/ff_core_support.py. These implementations
compute the same entropies as utils/entropies.py, contracting one channel use
at a time instead of materializing all 4**n Kraus operators.
"""

import torch


def _entropy_bits(matrix: torch.Tensor) -> torch.Tensor:
    """Von Neumann entropy in bits; sum over all eigenvalues (also across Schmidt blocks)."""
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

    def __call__(self, psi_ra) -> torch.Tensor:
        """Score a project model, normalized Schmidt coefficients [d], or a diagonal state [d,d]."""
        if not isinstance(psi_ra, torch.Tensor):
            psi_ra = psi_ra.getState()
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
