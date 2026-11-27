"""Construct repetition-like RBMs to separate representability from search failure.

This is a specified initialization, not a state discovered by optimization.
Amplitude weights are identical: w=2*bound/max(nv,nh), visible bias=-nh*w/2,
hidden bias=-nv*w/2. Phase parameters are zero. The symmetric amplitude favors
the two complementary bit strings. Successful controls prove this model can
reach their score; unsuccessful controls do not prove that the model cannot.
"""

import csv
import json
import math
from pathlib import Path

import torch

from models.nn_state import Model
from objectives import compute_ci, flat_parameters, problem
from trial_worker import save_torch, threshold_witness, write_json


def initialize_repetition(model, bound):
    nh = model.problemConfig["modelSpec"]["nh"]
    w = 2 * bound / max(model.nv, nh)
    with torch.no_grad():
        for name, parameter in zip(model.parameterNames, model.getParams()):
            value = 0.0
            if name.startswith("rbm_am."):
                if name.endswith("weights"):
                    value = w
                elif name.endswith("visible_bias"):
                    value = -nh * w / 2
                elif name.endswith("hidden_bias"):
                    value = -model.nv * w / 2
                else:
                    raise ValueError(f"Unknown amplitude parameter: {name}")
            parameter.fill_(value).clamp_(-bound, bound)
    return w


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = Path("resources/capacity_controls")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (3, 5, 7):
        nv = n + 1
        for nh in sorted({math.ceil(nv / 2), nv, 2 * nv, 12}):
            for bound in (3.0, 5.0, 10.0, 20.0):
                model = Model(problem(n, nh, 0.06))
                weight = initialize_repetition(model, bound)
                position = flat_parameters(model)
                result, calls = threshold_witness(model, position, 1e-7)
                with torch.no_grad():
                    psi = model.getState()
                    mass = float(psi.abs().square().flatten().topk(2).values.sum())
                    model.problemConfig["p"] = 0.0633
                    ci_0633 = float(compute_ci(model))
                row = dict(
                    n=n,
                    m=1,
                    nh=nh,
                    bound=bound,
                    weight=weight,
                    top_two_probability_mass=mass,
                    ci_at_p_00633=ci_0633,
                    threshold_p=None if result is None else result["threshold_p"],
                )
                if result is not None:
                    model.problemConfig["p"] = result["threshold_p"]
                    with torch.no_grad():
                        independent = float(compute_ci(model, "local_kraus"))
                    result.update(
                        problem=problem(n, nh, result["threshold_p"]),
                        verified=independent >= 1e-7 - 1e-10,
                        independent_ci=independent,
                        initialization="constructed repetition RBM",
                        source_trial=f"control_n{n}_h{nh}_b{bound:g}",
                    )
                    path = output / f"n{n}_h{nh}_b{bound:g}"
                    save_torch(path.with_suffix(".pt"), result)
                    write_json(
                        path.with_suffix(".json"),
                        {k: v for k, v in result.items() if k != "position"},
                    )
                rows.append(row)
                with (output / "results.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                if bound == 10 and nh == nv:
                    print(json.dumps(row), flush=True)
