"""Inspect a stated sample of the actual global proposal distribution.

Compare each recorded +/-20 draw with the SAME draw scaled to +/-10. Model and
p stay fixed. These are proposal diagnostics, not additional optimizer trials.
"""

# ruff: noqa: E402
# Load frozen study sources before importing project modules.

import csv
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import torch

from models.nn_state import Model
from objectives import compute_ci, problem
from trial_worker import write_json


def main():
    started = time.perf_counter()
    torch.set_num_threads(1)
    directory = ROOT / "trials/E10_n5_p0.0634_global_s6101"
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    config = saved["config"]
    records = saved["history"]
    assert config["optimizer"]["stagnation_limit"] == 0
    count = sum(len(r["evaluations"]["positions"]) for r in records)
    indices = [round(i * (count - 1) / 999) for i in range(1000)]
    per_update = len(records[0]["evaluations"]["positions"])
    assert all(len(r["evaluations"]["positions"]) == per_update for r in records)
    model = Model(problem(config["n"], config["nh"], config["p_start"], config["m"]))
    rows = []
    cache_errors = []
    with torch.no_grad():
        for sample, index in enumerate(indices):
            record = records[index // per_update]
            j = index % per_update
            samples = record["evaluations"]
            assert samples["kinds"][j] in ("restart", "scout")
            for bound, scale in [(20, 1.0), (10, 0.5)]:
                model.setParams(samples["positions"][j] * scale)
                model.problemConfig["p"] = config["p_start"]
                q = torch.linalg.svdvals(model.getState()).square()
                positive = q[q > 0]
                entropy = float(-(positive * positive.log2()).sum())
                if bound == 20:
                    ci = float(samples["objectives"][j])
                    if sample < 5:
                        cache_errors.append(abs(ci - float(compute_ci(model))))
                else:
                    ci = float(compute_ci(model))
                rows.append(
                    dict(
                        sample=sample,
                        epoch=record["epoch"],
                        kind=samples["kinds"][j],
                        bound=bound,
                        p=config["p_start"],
                        ci_bits=ci,
                        reference_entropy_bits=entropy,
                    )
                )
    assert max(cache_errors) < 1e-12
    output = ROOT / "resources/proposal_diagnostics.csv"
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for bound in [20, 10]:
        selected = [r for r in rows if r["bound"] == bound]
        summary.append(
            dict(
                bound=bound,
                samples=len(selected),
                median_reference_entropy_bits=statistics.median(
                    r["reference_entropy_bits"] for r in selected
                ),
                reference_entropy_cutoff_bits=0.01,
                reference_entropy_below_cutoff=sum(
                    r["reference_entropy_bits"] < 0.01 for r in selected
                ),
                ci_zero_tolerance_bits=1e-10,
                ci_within_zero_tolerance=sum(
                    abs(r["ci_bits"]) < 1e-10 for r in selected
                ),
                positive_ci_margin_bits=1e-7,
                positive_ci_at_margin=sum(r["ci_bits"] >= 1e-7 for r in selected),
            )
        )
    result = dict(
        source_trial=directory.name,
        sampling="1000 evenly spaced recorded global candidates; paired scale control",
        p=config["p_start"],
        cache_check_max_error=max(cache_errors),
        nominal_candidates=count,
        summary=summary,
        analysis_seconds=time.perf_counter() - started,
    )
    write_json(ROOT / "resources/proposal_diagnostics.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
