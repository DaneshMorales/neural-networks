"""Check biased repetition references; these are direct states, not trained RBMs."""

import csv
from pathlib import Path
import time

import torch

from objectives import local_output
from utils.entropies import coherentInformation

ROOT = Path(__file__).resolve().parent


def measure(n, q):
    psi = torch.zeros((2, 2**n), dtype=torch.complex128)
    psi[0, 0], psi[1, -1] = q**0.5, (1 - q) ** 0.5

    def ci(p, independent=False):
        return float(coherentInformation(local_output(psi, p, n, kraus=independent)))

    low, high = 0.0, 0.09
    while high - low > 1e-8:
        mid = (low + high) / 2
        if ci(mid) >= 1e-7:
            low = mid
        else:
            high = mid
    return dict(
        n=n,
        q=q,
        threshold_p=low,
        bracket_high=high,
        ci=ci(low),
        independent_ci=ci(low, True),
        ci_at_p00634=ci(0.0634),
        ci_margin_bits=1e-7,
        trained=False,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    started = time.perf_counter()
    rows = [
        measure(n, q)
        for n in [3, 5, 7]
        for q in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0001]
    ]
    with (ROOT / "resources/biased_repetition_controls.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for n in [3, 5, 7]:
        best = max((r for r in rows if r["n"] == n), key=lambda r: r["threshold_p"])
        print(dict(n=n, best_q=best["q"], threshold_p=best["threshold_p"]), flush=True)
    print(dict(total_seconds=time.perf_counter() - started), flush=True)
