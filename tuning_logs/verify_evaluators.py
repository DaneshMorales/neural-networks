"""Verify forward values and parameter/p gradients before using local CI."""

import argparse
import json
import time
from pathlib import Path

import torch

from models.nn_state import Model
from objectives import compute_ci, joint_output, local_output, problem


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(9401)
    rows = []
    for m in (1, 2):
        for n in range(1, 6):
            for p in (0.02, 0.06):
                model = Model(problem(n, 4, p, m))
                for parameter in model.getParams():
                    parameter.requires_grad_(True)
                psi = model.getState()
                with torch.no_grad():
                    reference = joint_output(psi, p, n)
                    formula = local_output(psi, p, n)
                    explicit = local_output(psi, p, n, kraus=True)
                model.problemConfig["p"] = torch.tensor(
                    p, dtype=torch.float64, requires_grad=True
                )
                params = model.getParams() + [model.problemConfig["p"]]
                values, grads = [], []
                for method in ("joint", "local", "local_kraus"):
                    value = compute_ci(model, method)
                    values.append(float(value.detach()))
                    grads.append(
                        torch.cat(
                            [
                                g.detach().reshape(-1)
                                for g in torch.autograd.grad(value, params)
                            ]
                        )
                    )
                h = 1e-6
                with torch.no_grad():
                    model.problemConfig["p"] = p + h
                    high = compute_ci(model).item()
                    model.problemConfig["p"] = p - h
                    low = compute_ci(model).item()
                gradient_error = max(
                    (grads[i] - grads[0]).abs().max().item() for i in (1, 2)
                )
                row = dict(
                    m=m,
                    n=n,
                    p=p,
                    rho_error=(formula - reference).abs().max().item(),
                    kraus_rho_error=(explicit - reference).abs().max().item(),
                    ci_error=max(abs(v - values[0]) for v in values),
                    gradient_error=gradient_error,
                    p_finite_difference_error=abs(
                        (high - low) / (2 * h) - grads[1][-1].item()
                    ),
                )
                row["passed"] = (
                    row["rho_error"] < 1e-11
                    and row["kraus_rho_error"] < 1e-11
                    and row["ci_error"] < 1e-10
                    and gradient_error < 1e-9
                    and row["p_finite_difference_error"] < 2e-5
                )
                rows.append(row)
    return dict(
        passed=all(r["passed"] for r in rows),
        cases=rows,
        max_errors={
            key: max(r[key] for r in rows)
            for key in (
                "rho_error",
                "kraus_rho_error",
                "ci_error",
                "gradient_error",
                "p_finite_difference_error",
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("evaluator_verification.json")
    )
    args = parser.parse_args()
    start = time.perf_counter()
    result = verify()
    result["seconds"] = time.perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}), flush=True)
    raise SystemExit(0 if result["passed"] else 1)
