"""Resolve coarse threshold ties inside a trial's original final candidate pool.

No training and no full archive search. Recheck the last eight p-stage winners,
the maximum-CI stage, final incumbent and final Bee sites at 1e-8 resolution.
Include the original witness; retain all original scores and files unchanged.
"""

# ruff: noqa: E402
# Select frozen study sources before importing project modules.
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import torch

from models.nn_state import Model
from objectives import compute_ci, problem
from trial_worker import save_torch, threshold_witness, write_json
from validate_saved import validate


def refine(directory):
    started = time.perf_counter()
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    config = saved["config"]
    original = torch.load(
        directory / "witness.pt", map_location="cpu", weights_only=False
    )
    stages = sorted(saved["stage_best"].values(), key=lambda row: row["p"])
    candidates = [("original witness", original["position"])]
    candidates += [
        (f"recent p={row['p']:.12g} stage", row["position"]) for row in stages[-8:]
    ]
    if stages:
        peak = max(stages, key=lambda row: row["ci"])
        candidates.append((f"maximum-CI p={peak['p']:.12g} stage", peak["position"]))
    candidates.append(("final incumbent", saved["best_position"]))
    if config["optimizer"]["optimizerType"] == "Bee":
        last = saved["history"][-1]
        candidates += [
            (f"final retained site {int(identifier)}", position)
            for identifier, position in zip(last["site_ids"], last["positions"])
        ]
    unique = []
    for kind, position in candidates:
        if not any(torch.equal(position, previous) for _, previous in unique):
            unique.append((kind, position))

    margin = config.get("ci_margin", 1e-7)
    tolerance = 1e-8
    model = Model(
        problem(config["n"], config["nh"], config["p_start"], config.get("m", 1))
    )
    best, calls = threshold_witness(model, unique[0][1], margin, tolerance=tolerance)
    before = best["threshold_p"]
    winner_kind = unique[0][0]
    for kind, position in unique[1:]:
        model.setParams(position)
        model.problemConfig["p"] = best["threshold_p"] + tolerance
        with torch.no_grad():
            ci = float(compute_ci(model))
        calls += 1
        if ci < margin:
            continue
        result, count = threshold_witness(model, position, margin, tolerance=tolerance)
        calls += count
        if result is not None and result["threshold_p"] > best["threshold_p"]:
            best, winner_kind = result, kind

    best.update(
        problem=dict(original["problem"], p=best["threshold_p"]),
        source_trial=config["id"] + "_fine_pool",
    )
    path = directory / "fine_pool_witness.pt"
    save_torch(path, best)
    check = validate(path, ROOT / "validation", margin=margin, tolerance=tolerance)
    report = dict(
        id=config["id"],
        candidate_count=len(unique),
        original_witness_fine_p=before,
        fine_pool_p=check["threshold_p"],
        winner_kind=winner_kind,
        selection_calls=calls,
        verified=check["verified"],
        gradient_verified=check["gradient_verified"],
        seconds=time.perf_counter() - started,
        checked_utc=check["checked_utc"],
        selection="original retained candidate pool; no new training or archive search",
    )
    write_json(directory / "fine_pool_check.json", report)
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for directory in args.directories:
        refine(directory)
