"""Illustrate the central observation with three fixed states in the SAME space.

All states have m=1,n=5. Repetition uses 1, 3 or 5 inputs; remaining inputs are
fixed in |0>. These are controls, not states discovered by this tuning run.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from objectives import local_output
from utils.entropies import coherentInformation


if __name__ == '__main__':
    torch.set_num_threads(1)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for k, color in zip((1, 3, 5), ('#3978b5', '#dc8a26', '#318b64')):
        psi = torch.zeros((2, 32), dtype=torch.complex128)
        psi[0, 0] = 2**-.5
        psi[1, 2**k-1] = 2**-.5
        values = []
        grid = np.unique(np.r_[np.linspace(.02, .067, 160), .04, .055, .063, .0634])
        for p in grid:
            noise = torch.tensor(p, dtype=torch.float64, requires_grad=True)
            ci = coherentInformation(local_output(psi, noise, 5))
            slope, = torch.autograd.grad(ci, noise)
            rows.append(dict(n=5, repetition_uses=k, p=p, ci_bits=float(ci.detach()),
                             dci_dp=float(slope.detach())))
            values.append(float(ci.detach()))
        for ax in axes:
            ax.plot(grid, values, color=color, label=f'{k}-input repetition', lw=1.6)
    for ax in axes:
        ax.axhline(0, color='black', lw=1.2)
        ax.set(xlabel='p', ylabel='CI (bits)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set(title='Same m=1, n=5 channel; different fixed states', xlim=(.02, .067))
    axes[0].legend()
    axes[1].set(title='Near the threshold: the ranking changes', xlim=(.0625, .0636), ylim=(-.002, .003))
    Path('plots').mkdir(exist_ok=True)
    fig.savefig('plots/central_observation_controls.png', dpi=160)
    with Path('resources/reference_curves.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps([r for r in rows if r['p'] in (.02, .055, .0634)]), flush=True)
