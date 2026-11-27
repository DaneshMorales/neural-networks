"""Fixed-state controls: Bell/repetition states, without training an RBM."""

import argparse
import csv
import json
from pathlib import Path

import torch

from objectives import local_output
from utils.entropies import coherentInformation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-n", type=int, default=9)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--output", type=Path, default=Path("resources/reference_states.csv")
    )
    args = parser.parse_args()
    if args.max_n < 1 or args.tolerance <= 0:
        parser.error("max-n and tolerance must be positive.")
    torch.set_num_threads(1)
    rows = []
    for n in range(1, args.max_n + 1):
        psi = torch.zeros((2, 2**n), dtype=torch.complex128)
        psi[0, 0] = 2**-0.5
        psi[1, -1] = 2**-0.5

        def ci(p):
            return float(coherentInformation(local_output(psi, p, n)))

        low, high = 0.0, 0.09
        while high - low > args.tolerance:
            mid = (low + high) / 2
            if ci(mid) >= 1e-7:
                low = mid
            else:
                high = mid
        independent = float(coherentInformation(local_output(psi, low, n, kraus=True)))
        row = dict(
            m=1,
            n=n,
            state="Bell" if n == 1 else "repetition",
            threshold_p=low,
            bracket_high=high,
            ci_bits=ci(low),
            independent_ci=independent,
            ci_margin_bits=1e-7,
            bracket_tolerance=args.tolerance,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    output = args.output
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
