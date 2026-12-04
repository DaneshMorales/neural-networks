"""Dicke-basis depolarizing channel and independent positive-CI check."""
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import xlogy

from .agarwal_sectors import dimS_lambda, getYoungDiagramsList


def add_symmetric_qubit(previous, length, highest_weight, p):
    """Maximum-spin output of length identical local channels, in the Dicke basis."""
    w = np.arange(min(length, highest_weight) + 1)
    u = np.arange(length + 1)
    v = u[None, None, :] - w[:, None, None] + w[None, :, None]
    valid = (v >= 0) & (v <= length)
    v_safe = v.clip(0, length)
    # Coefficients for adjoining a final zero or one to a Dicke state.
    input_cg = [np.sqrt(1 - w / length), np.sqrt(w / length)]
    output_cg = [np.sqrt(1 - u / length), np.sqrt(u / length)]
    a, b, c = 1 - 2*p, 2*p, 1 - 4*p
    local = [(0,0,0,0,a), (0,0,1,1,b), (1,1,0,0,b),
             (1,1,1,1,a), (0,1,0,1,c), (1,0,1,0,c)]
    result = np.zeros(v.shape)
    for x, y, row, col, value in local:
        indices = np.ix_((w-x).clip(0, previous.shape[0]-1),
                         (w-y).clip(0, previous.shape[1]-1),
                         (u-row).clip(0, previous.shape[2]-1))
        scale = input_cg[x][:, None] * input_cg[y][None, :]
        result += value * scale[:, :, None] * output_cg[row] * output_cg[col][v_safe] * previous[indices]
    return result * valid


def sector_transfer(n, length, weights, symmetric, p):
    """Map each supported Dicke matrix unit to one multiplicity-weighted spin block."""
    s = (n - length) // 2
    multiplicity = dimS_lambda(n, n-s)
    factor = multiplicity * ((1-2*p)*(2*p))**s
    d = length + 1
    rows, cols, values = [], [], []
    for i, wi in enumerate(weights):
        for j, wj in enumerate(weights):
            band = np.zeros(d)
            for h in range(max(0, wi-length, wj-length), min(2*s, wi, wj)+1):
                ratio = (math.comb(length, wi-h)*math.comb(length, wj-h)
                         / (math.comb(n, wi)*math.comb(n, wj)))
                band += factor * math.comb(2*s, h) * math.sqrt(ratio) * symmetric[wi-h, wj-h]
            u = np.flatnonzero(band)
            rows.extend(u*d + u-wi+wj)
            cols.extend([i*len(weights)+j]*len(u))
            values.extend(band[u])
    return coo_matrix((values, (rows, cols)), shape=(d*d, len(weights)**2)).tocsr()


class DepolScore:
    def __init__(self, n, weights, p):
        self.weights = list(weights)
        if self.weights != sorted(set(self.weights)):
            raise ValueError("Supply unique Dicke weights in increasing column order.")
        if not self.weights or min(self.weights)<0 or max(self.weights)>n or not 0<=p<=0.25:
            raise ValueError("Check the Dicke weights and per-Pauli noise probability.")
        gap = math.gcd(*(np.diff(self.weights).tolist() or [1]))
        self.blocks = []
        symmetric = np.ones((1,1,1))
        sector_lengths = {2*lam-n for lam in getYoungDiagramsList(n)}
        for length in range(n+1):
            if length:
                symmetric = add_symmetric_qubit(symmetric, length, max(self.weights), p)
            if length in sector_lengths:
                d = length+1
                transfer = sector_transfer(n, length, self.weights, symmetric, p)
                # Only equal residues couple. Pack equal-sized blocks for batched diagonalization.
                for size in sorted({len(range(r,d,gap)) for r in range(min(gap,d))}):
                    groups = [np.arange(r,d,gap) for r in range(min(gap,d)) if len(range(r,d,gap))==size]
                    indices = np.stack(groups)
                    rows = (indices[:,:,None]*d + indices[:,None,:]).ravel()
                    self.blocks.append((size, transfer[rows]))

    def __call__(self, coefficients):
        c = np.asarray(coefficients, dtype=complex)
        if c.shape != (2,len(self.weights)) or abs(np.linalg.norm(c)-1)>1e-10:
            raise ValueError("Expected normalized coefficients indexed by reference and Dicke weight.")
        rho = np.einsum("ri,sj->ijrs", c, c.conj()).reshape(c.shape[1]**2,4)
        trace, ci = 0., 0.
        for size, transfer in self.blocks:
            blocks = (transfer @ rho).reshape(-1,size,size,2,2)
            system = blocks.trace(axis1=3,axis2=4)
            joint = blocks.transpose(0,3,1,4,2).reshape(-1,2*size,2*size)
            b, rb = np.linalg.eigvalsh(system), np.linalg.eigvalsh(joint)
            if min(b.min(),rb.min()) < -1e-11:
                raise ArithmeticError("Negative output eigenvalue.")
            trace += rb.sum()
            ci += (xlogy(rb.clip(0),rb.clip(0)).sum() - xlogy(b.clip(0),b.clip(0)).sum()) / math.log(2)
        if not np.isfinite(ci) or abs(trace-1)>1e-10:
            raise ArithmeticError(f"Output trace {trace} or CI {ci} failed validation.")
        return ci  # bits per block


def independent_ci(n, weights, p, coeff):
    """Verify a witness by extracting generating-polynomial coefficients directly."""
    from math import comb, gcd, sqrt
    from functools import lru_cache

    weights = list(weights)
    coeff = np.asarray(coeff, dtype=complex)
    if weights != sorted(set(weights)) or not weights or weights[0]<0 or weights[-1]>n:
        raise ValueError("Use sorted distinct Dicke weights in [0,n].")
    if coeff.shape != (2,len(weights)) or not 0<=p<=.25 or not np.isclose(np.linalg.norm(coeff),1,rtol=0,atol=1e-10):
        raise ValueError("Check the noise probability and normalization of the two reference rows.")
    highest = weights[-1]
    a, b, c = 1-2*p, 2*p, 1-4*p
    # M = [[a+bxy, cy], [cx, b+axy]] for the channel applied to
    # (|0>+x|1>)(<0|+y<1|). Off-diagonal powers absorb all unmatched x and y.
    def linear_power(constant, slope, exponent):
        return np.array([comb(exponent,t)*constant**(exponent-t)*slope**t
                         for t in range(min(highest,exponent)+1)])
    upper = [linear_power(a,b,k) for k in range(n+1)]
    lower = [linear_power(b,a,k) for k in range(n+1)]
    normalizers = [sqrt(comb(n,w)) for w in weights]
    # Only collect nonnegative output bands; the joint matrix is Hermitian.
    bands = {}
    for i, wi in enumerate(weights):
        for j, wj in enumerate(weights[:i+1]):
            pair = np.outer(coeff[:,i], coeff[:,j].conj())/(normalizers[i]*normalizers[j])
            bands.setdefault(wi-wj,[]).append((wi,pair))
    gap = gcd(*(np.diff(weights).tolist() or [1]))
    ci = total_mass = 0.
    for s in range(n//2+1):
        length = n-2*s
        d = length+1
        block = np.zeros((d,d,2,2),complex)
        multiplicity = comb(n,s)-(comb(n,s-1) if s else 0)
        sector_scale = multiplicity*(a*b)**s
        determinant = linear_power(1.,1.,2*s)
        @lru_cache(None)
        def matched(k,l):
            # Coefficients of (1+z)^(2s) (a+bz)^k (b+az)^l, z=xy.
            return np.convolve(np.convolve(upper[k],lower[l])[:highest+1],determinant)[:highest+1]
        for delta, pairs in bands.items():
            for u in range(delta,d):
                v = u-delta
                # Sum over the overlap of row and column bit strings. t row
                # ones have a zero in the corresponding column position.
                polynomial = np.zeros(highest+1)
                for t in range(delta, min(u,length-v,highest)+1):
                    overlap = u-t
                    k = length-v-t
                    powers = matched(k,overlap)
                    count = comb(u,t)*comb(length-u,t-delta)
                    end = min(highest+1,t+len(powers))
                    polynomial[t:end] += count*c**(2*t-delta)*powers[:end-t]
                scale = sector_scale*sqrt(comb(length,u)/comb(length,v))
                for wi,pair in pairs:
                    block[u,v] += (scale*polynomial[wi])*pair
                if u!=v:
                    block[v,u] = block[u,v].conj().T
        for r in range(min(gap,d)):
            short = block[r::gap,r::gap]
            size = len(short)
            marginal = short.trace(axis1=2,axis2=3)
            joint = short.transpose(2,0,3,1).reshape(2*size,2*size)
            mass = np.trace(marginal).real
            if mass<=1e-25:
                continue
            total_mass += mass
            ev_b = np.linalg.eigvalsh(marginal/mass)
            ev_rb = np.linalg.eigvalsh(joint/mass)
            if min(ev_b.min(), ev_rb.min()) < -1e-10:
                raise ArithmeticError("Negative eigenvalue in independent witness check.")
            ev_b, ev_rb = ev_b.clip(0), ev_rb.clip(0)
            ci += mass*(xlogy(ev_rb,ev_rb).sum()-xlogy(ev_b,ev_b).sum())/math.log(2)
        matched.cache_clear()
    np.testing.assert_allclose(total_mass,1,atol=1e-10,rtol=0)
    return ci
