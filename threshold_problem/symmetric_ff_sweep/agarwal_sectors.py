"""Two-row Young diagrams in the notation of Agarwal et al.

Adapted from getYoungDiagramsList and dimS_lambda in irrep.ipynb:
https://github.com/avantikaag03/Enhanced-quantum-capacity-thresholds-from-symmetry/blob/1c5b6fc05aac22ee66bb3c3076ace0ac776aafe7/irrep.ipynb
"""

from math import comb


def getYoungDiagramsList(n: int) -> list:
    """List the possible first row lengths of a two-row diagram on n qubits."""
    return list(range((n + 1) // 2, n + 1))


def dimS_lambda(n: int, lam: int) -> int:
    """Multiplicity of the spin (2*lam - n)/2 representation, as an exact integer."""
    return comb(n + 1, lam + 1) * (2 * lam - n + 1) // (n + 1)
