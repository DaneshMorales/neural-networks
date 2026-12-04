"""Seven-coefficient FF profile and project PSO/Bees objective."""
import math
import time

import numpy as np
import torch
from scipy.special import xlogy

from optimizer.factory import generateOptimizer
from utils.ff_state import Cosine, getState, make_ff
from .symmetric_channel import DepolScore

PAPER_P = 0.06491119062628092  # Maximum in the authors' updated depolarizing table.
FLOOR = 1e-7  # Positive total CI threshold, in bits.
PILOT_BETAS = {
    100: np.array([-1.192652772828018, -1.9825146349745622, -0.4438410894542307, -0.23144534744517284, -0.13876382561867645, -0.045023771741776866, -0.026816742900775115]),
    150: np.array([-3.614981012900307, -3.4692169884034016, -1.3883528315058757, -0.8021529884490941, -0.4140136576172278, -0.14653197155738393, -0.05020993835831103]),
}

def harmonic_ff(n, beta, cutoff=34):
    """Make a project polar FF on labels (reference bit, rescaled Dicke angle)."""
    cutoff = min(n, cutoff)
    if cutoff < 1:
        raise ValueError("A positive number of system qubits is required.")
    weights = [w for w in range(cutoff+1) if w % 3 in (0,1)]
    w = torch.tensor(weights, dtype=torch.float64)
    theta = torch.acos(2*w/cutoff - 1)
    labels = torch.stack([torch.stack([torch.full_like(theta,r),theta],dim=-1)
                          for r in (0,1)])
    degree = len(beta)
    net = make_ff(2, [(degree,Cosine)], "polar", seed=0, state_structure="symmetric")
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].weight[:,1] = torch.arange(1,degree+1,dtype=torch.float64)
        net[0].bias.zero_()
        net[2].weight.zero_()
        net[2].bias.zero_()
        net[2].weight[0] = torch.as_tensor(beta,dtype=torch.float64)
    net[0].requires_grad_(False)
    return weights, net, labels


def harmonic_state(net, labels, weights):
    """Apply the fixed residue mask and the two fixed reference probabilities."""
    row = torch.arange(2)[:,None]
    residue = torch.tensor(weights)[None,:] % 3
    c = getState(net,labels) * (row == residue)
    c = c / torch.linalg.vector_norm(c,dim=1,keepdim=True)
    return c * torch.sqrt(torch.tensor([.45,.55],dtype=torch.float64))[:,None]


class ProfileParameters:
    """Expose exactly the seven learned log-amplitude weights to our optimizers."""
    parameterNames = ["harmonic_weights"]

    def __init__(self, beta, p):
        self.beta = torch.tensor(beta, dtype=torch.float64)
        self.problemConfig = {"p": float(p)}

    def getParams(self):
        return [self.beta]

    def setParams(self, position):
        self.beta.copy_(position)


def native_population_fit(method, beta0, score_beta, *, p, seed=42, population=12,
                          epochs=40, max_evals=None, seconds=None, spread=.25):
    """Maximize block CI for one noise value with the project's PSO or Bee backend."""
    beta0 = np.asarray(beta0, dtype=np.float64)
    if beta0.shape != (7,) or not np.isfinite(beta0).all():
        raise ValueError("Expected seven finite initial profile weights.")
    if method not in ("PSO", "Bee") or population < 2 or epochs < 1 or spread <= 0:
        raise ValueError("Choose PSO or Bee, at least two candidates, positive epochs and spread.")
    if max_evals is None:
        max_evals = (epochs+1)*population
    if max_evals < 1 or (seconds is not None and seconds <= 0):
        raise ValueError("The training budget must be positive.")

    # Both start with the same seven weights in candidate 0 and the same initial spread.
    bound = max(10., float(np.max(np.abs(beta0))) + spread)
    config = dict(optimizerType=method, seed=int(seed), init_spread=spread,
                  min_param_value=-bound, max_param_value=bound)
    if method == "PSO":
        config.update(num_particles=population, max_velocity=spread)
    else:
        config.update(n_sites=population, n_elite_sites=max(1,population//4),
                      n_foragers_site=1, n_foragers_elite=3, n_scouts=max(1,population//4),
                      initial_ngh=spread/bound)

    start = time.monotonic()
    best_beta, best_ci, first_ci = None, -np.inf, None
    first_positive_eval, evaluations = None, 0

    class BudgetReached(Exception):
        pass

    def objective(model):
        nonlocal evaluations, first_positive_eval, first_ci, best_ci, best_beta
        if evaluations >= max_evals or (evaluations and seconds is not None and time.monotonic()-start >= seconds):
            raise BudgetReached
        beta = model.beta.detach().numpy()
        ci = float(score_beta(beta))
        if not np.isfinite(ci):
            raise FloatingPointError("The CI objective returned a nonfinite value.")
        evaluations += 1
        if evaluations == 1:
            first_ci = ci
        if first_positive_eval is None and ci > FLOOR:
            first_positive_eval = evaluations
        if ci > best_ci:
            best_ci, best_beta = ci, beta.copy()
        return ci

    optimizer = generateOptimizer(ProfileParameters(beta0,p), config, objective=objective)
    try:
        for _ in range(epochs):
            optimizer.step()
            if evaluations >= max_evals:
                break
    except BudgetReached:
        # A partially scored population can contain the best evaluated state.
        pass
    return dict(beta=best_beta, ci_bits=best_ci, first_ci=first_ci, evaluations=evaluations,
                first_positive_eval=first_positive_eval, epochs=optimizer.epoch,
                seconds=time.monotonic()-start)


def population_profile_objective(n, p, cutoff):
    """Build one channel and reuse it for every seven-weight candidate at this noise."""
    weights, net, labels = harmonic_ff(n, np.zeros(7), cutoff)
    evaluator = DepolScore(n,weights,p)
    parts = []
    for size, transfer in evaluator.blocks:
        u = np.arange(size)
        # Within each joint sector, output weight minus reference bit is conserved mod 3.
        groups = [(u[u%3==r], u[(u-1)%3==r]) for r in range(3)]
        parts.append((size,transfer,groups))

    def coefficients(beta):
        with torch.no_grad():
            net[2].weight[0].copy_(torch.as_tensor(beta,dtype=torch.float64))
            return harmonic_state(net,labels,weights).numpy()

    def entropy(block):
        ev = np.linalg.eigvalsh(block)
        if ev.size and ev.min() < -1e-11:
            raise ArithmeticError("Invalid density block.")
        ev = ev.clip(0)
        return -xlogy(ev,ev).sum()/math.log(2)

    def score(beta):
        c = coefficients(beta).real  # the profile has zero phase
        rho = np.einsum("ri,sj->ijrs",c,c).reshape(len(weights)**2,4)
        ci = 0.
        for size,transfer,groups in parts:
            out = (transfer @ rho).reshape(size,size,2,2)
            system = out[:,:,0,0]+out[:,:,1,1]
            for a,b in groups:
                idx = (a,b)
                joint = np.block([[out[:,:,r,s][np.ix_(u,v)] for s,v in enumerate(idx)]
                                  for r,u in enumerate(idx)])
                ci += entropy(system[np.ix_(a,a)]) - entropy(joint)
        return float(ci)
    return weights, coefficients, score, evaluator
