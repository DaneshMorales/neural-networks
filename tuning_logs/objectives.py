"""CI evaluators for this study. Model state and entropy come from the repository.

The local implementation avoids forming 4**n joint Kraus matrices. It implements
exactly the same single-qubit channel with probabilities (1-3p, p, p, p).
Use verify_evaluators.py before trusting it on a new code revision or machine.
"""

import torch

from utils.algebra import applyChannel_toPure
from utils.channels import getDepolKraus
from utils.entropies import coherentInformation


def joint_output(psi, p, n):
    """Repository channel implementation; independent small-n reference."""
    return applyChannel_toPure(psi, getDepolKraus(p), n)


def local_output(psi, p, n, *, kraus=False):
    """Apply each channel to its own ket/bra axes; preserve Torch gradients.

    For one qubit, N_p(X) = (1-4p) X + 2p I Tr_qubit(X). The optional Kraus
    branch instead contracts the four explicit 2x2 operators at every site.
    Both return the repository's [R,R,B,B] density-tensor convention.
    """
    r, a = psi.shape
    p = torch.as_tensor(p, dtype=torch.float64, device=psi.device)
    rho = (psi[:, None, :, None] * psi.conj()[None, :, None, :]).reshape(
        [r, r] + [2] * (2 * n)
    )
    eye = torch.eye(2, dtype=psi.dtype, device=psi.device)
    operators = getDepolKraus(p).to(psi.device) if kraus else None
    for site in range(n):
        ket, bra = 2 + site, 2 + n + site
        order = [axis for axis in range(2 + 2 * n) if axis not in (ket, bra)] + [
            ket,
            bra,
        ]
        inverse = [order.index(axis) for axis in range(2 + 2 * n)]
        moved = rho.permute(order)
        if kraus:
            updated = torch.einsum(
                "kai,...ij,kbj->...ab", operators, moved, operators.conj()
            )
        else:
            traced = moved.diagonal(dim1=-2, dim2=-1).sum(-1)
            updated = (1 - 4 * p) * moved + 2 * p * traced[..., None, None] * eye
        rho = updated.permute(inverse)
    return rho.reshape(r, r, a, a)


def compute_ci(model, method="local"):
    """Scalar CI in bits, evaluated using model.getState() and its current p."""
    psi = model.getState()
    p, n = model.problemConfig["p"], model.problemConfig["n"]
    if method == "joint":
        rho = joint_output(psi, p, n)
    else:
        rho = local_output(psi, p, n, kraus=method == "local_kraus")
    return coherentInformation(rho)


def flat_parameters(model):
    """Independent, graph-free CPU vector including every selected bias."""
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.getParams()]).clone()


def parameter_layout(model):
    """Name each flat [start, stop) range, including every selected bias."""
    layout = []
    start = 0
    for name, parameter in zip(model.parameterNames, model.getParams()):
        stop = start + parameter.numel()
        layout.append(
            dict(name=name, shape=tuple(parameter.shape), start=start, stop=stop)
        )
        start = stop
    return layout


def problem(n, nh, p, m=1):
    return dict(
        n=n,
        m=m,
        dR=2,
        dA=2,
        basisType="raw",
        encoding="d-ary",
        modelType="RBM",
        modelSpec={"nh": nh},
        channelType="Depol",
        p=p,
    )
