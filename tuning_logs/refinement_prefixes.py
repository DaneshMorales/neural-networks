"""Measure how many Adam updates are useful, using saved best-weight snapshots."""

# ruff: noqa: E402
# Load frozen study sources before importing project modules.

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import torch

from models.nn_state import Model
from objectives import compute_ci, problem
from trial_worker import save_torch, threshold_witness, write_json


def prefixes(directory, epochs):
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    config = saved["config"]
    history = {row["epoch"]: row for row in saved["adam_history"]}
    progress = {
        int(row["epoch"]): row
        for row in csv.DictReader((directory / "progress.csv").open())
    }
    model = Model(
        problem(config["n"], config["nh"], config["p_start"], config.get("m", 1))
    )
    rows = []
    for epoch in epochs:
        if epoch == 0:
            position = saved.get("initial_position")
            if position is None:
                continue
            elapsed = 0.0
        elif epoch in history:
            snapshot = history[epoch]
            position = snapshot.get("best_position", snapshot["position"])
            elapsed = float(progress[epoch]["active_seconds"])
        else:
            continue
        result, _ = threshold_witness(model, position, 1e-7, tolerance=1e-8)
        independent = None
        if result is not None:
            model.problemConfig["p"] = result["threshold_p"]
            with torch.no_grad():
                independent = float(compute_ci(model, "local_kraus"))
            result.update(
                problem=problem(
                    config["n"], config["nh"], result["threshold_p"], config.get("m", 1)
                ),
                source_trial=config["id"] + f"_epoch{epoch}",
                parent_trial=config["id"],
                source_epoch=epoch,
                independent_ci=independent,
            )
            destination = directory / "prefixes" / f"epoch_{epoch}"
            destination.mkdir(parents=True, exist_ok=True)
            save_torch(destination / "witness.pt", result)
            write_json(
                destination / "witness.json",
                {k: v for k, v in result.items() if k != "position"},
            )
        rows.append(
            dict(
                trial=config["id"],
                n=config["n"],
                nh=config["nh"],
                lr=config["optimizer"]["lr"],
                epoch=epoch,
                training_seconds_at_prefix=elapsed,
                threshold_p=None if result is None else result["threshold_p"],
                independent_ci=independent,
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument(
        "--epochs", nargs="+", type=int, default=[0, 10, 25, 50, 100, 300, 1000]
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = []
    for directory in args.directories:
        result.extend(prefixes(directory, args.epochs))
    output = ROOT / "refinement_prefixes.csv"
    old = list(csv.DictReader(output.open())) if output.exists() else []
    for row in old:
        if "incremental_training_seconds" in row:
            row["training_seconds_at_prefix"] = row.pop("incremental_training_seconds")
    keys = {(row["trial"], str(row["epoch"])) for row in result}
    old = [row for row in old if (row["trial"], str(row["epoch"])) not in keys]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(old + result)
    print(json.dumps(result), flush=True)
