"""Exact coherent information for permutation-symmetric FF states on small qubit registers."""

from math import comb, sqrt

import torch

from utils.algebra import applyChannel_toPure
from utils.entropies import vonNeumannEntropy


def _dicke_basis(n, like):
    """Orthonormal columns; column w is uniform on strings of Hamming weight w."""
    weights = torch.tensor([i.bit_count() for i in range(2**n)], device=like.device)
    counts = torch.tensor([comb(n, w) for w in range(n + 1)],
                          device=like.device, dtype=like.real.dtype)
    return (weights[:, None] == torch.arange(n + 1, device=like.device)).to(like.dtype) / counts.sqrt()


class SymmetricProductChannel:
    """Fixed single-qubit channel repeated on n sites. Score a project model or normalized [R,2**n] state.

    Construction caches the projected channel once using the project's dense channel operation.
    This is intended for small n (such as 5). Reference dimension is unrestricted.
    """

    @torch.no_grad()
    def __init__(self, kraus, n):
        if n < 1 or kraus.ndim != 3 or kraus.shape[1:] != (2, 2):
            raise ValueError("Expected n >= 1 and single-qubit Kraus operators of shape [k, 2, 2].")
        self.n = n
        self.dicke = _dicke_basis(n, kraus)
        # For each pair w,v this gives the channel image of |D_w><D_v|.
        probe = self.dicke.T.contiguous() / sqrt(n + 1)
        outputs = (n + 1) * applyChannel_toPure(probe, kraus, n)

        self.sectors = []
        singlet = kraus.new_tensor([0, 1, -1, 0]) / sqrt(2)
        paired = kraus.new_ones(1)
        for pairs in range(n // 2 + 1):
            remaining = n - 2 * pairs
            size = remaining + 1
            # Singlet pairs times a symmetric spin multiplet pick one copy of spin j=remaining/2.
            basis = torch.kron(paired[:, None], _dicke_basis(remaining, kraus))
            transfer = basis.mH @ outputs @ basis
            multiplicity = comb(n, pairs) - (comb(n, pairs - 1) if pairs else 0)
            self.sectors.append((size, multiplicity, transfer.reshape((n + 1)**2, size**2)))
            paired = torch.kron(paired, singlet)

    def __call__(self, model_or_state):
        psi = model_or_state if isinstance(model_or_state, torch.Tensor) else model_or_state.getState()
        if psi.ndim != 2 or psi.shape[1] != 2**self.n:
            raise ValueError(f"Expected a state with {2**self.n} system amplitudes per reference row.")
        coefficients = psi @ self.dicke
        tol = 16 * torch.finfo(psi.real.dtype).eps
        # Repeated FF inputs can differ by a few ulps after the polar readout.
        if not torch.allclose(coefficients @ self.dicke.mH, psi, atol=max(tol, 1e-12), rtol=tol):
            raise ValueError("Symmetric scoring requires equal amplitudes for system strings of equal weight.")
        ref = psi.shape[0]
        pairs = (coefficients[:, None, :, None] * coefficients.conj()[None, :, None, :]).reshape(ref**2, -1)
        total = psi.real.new_zeros(())
        for size, multiplicity, transfer in self.sectors:
            rb = (pairs @ transfer).reshape(ref, ref, size, size)
            marginal = rb.diagonal(dim1=0, dim2=1).sum(dim=-1)
            joint = rb.permute(0, 2, 1, 3).reshape(ref * size, ref * size)
            total = total + multiplicity * (vonNeumannEntropy(marginal) - vonNeumannEntropy(joint))
        return total / self.n
