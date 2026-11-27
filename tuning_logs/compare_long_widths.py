"""Compare n=7 incumbents at a shared objective-call budget, without training.

Uses E12 widths 8/16 and E22 width 4 on seeds 9101/9102. Pick the last completed
update within the common budget, including any continuation refresh at that
epoch. Recheck that incumbent's frozen threshold. This is a prefix comparison,
not an exhaustive search of earlier candidates or the final 100k-call results.
"""

# ruff: noqa: E402
# Select frozen project sources and a headless plotting backend first.
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from models.nn_state import Model
from objectives import compute_ci, problem
from trial_worker import save_torch, threshold_witness
from validate_saved import validate


def trial_name(nh, seed):
    if nh == 4:
        return f"E22_n7_cold_nh4_60k_s{seed}"
    if nh == 8:
        return f"E12_n7_cold_nh8_100k_s{seed}"
    return f"E12_n7_cold_100k_s{seed}"


def check_prefix(directory, progress, budget):
    """Evaluate one actual post-update incumbent; never take a future snapshot."""
    selected = max(
        (r for r in progress if int(r["calls"]) <= budget),
        key=lambda r: int(r["epoch"]),
    )
    epoch = int(selected["epoch"])
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    config = saved["config"]
    contexts = [
        r for r in saved["history"] + saved["refresh_history"] if r["epoch"] == epoch
    ]
    record = max(contexts, key=lambda r: r["objective_version"])
    if abs(float(record["p"]) - float(selected["p"])) > 1e-12:
        raise ValueError(f"Prefix p context differs from progress.csv: {directory}")
    position = record["best_position"]
    model = Model(problem(config["n"], config["nh"], 0.0634, config["m"]))
    model.setParams(position)
    with torch.no_grad():
        goal_ci = float(compute_ci(model))
    witness, calls = threshold_witness(model, position, 1e-7, tolerance=1e-8)
    checked = None
    if witness is not None:
        witness.update(
            problem=problem(7, config["nh"], witness["threshold_p"], 1),
            source_trial=config["id"] + f"_calls{budget}",
        )
        path = directory / f"budget_{budget}_witness.pt"
        save_torch(path, witness)
        checked = validate(path, ROOT / "validation")
    return dict(
        id=config["id"],
        nh=config["nh"],
        seed=config["seed"],
        comparison_call_budget=budget,
        calls_at_snapshot=int(selected["calls"]),
        epoch=epoch,
        training_seconds_at_snapshot=float(selected["active_seconds"]),
        recorded_p=float(selected["p"]),
        ci_at_p00634=goal_ci,
        reached_p00634=goal_ci >= 1e-7,
        threshold_p=None if checked is None else checked["threshold_p"],
        verified=(
            False
            if checked is None
            else checked["verified"] and checked["gradient_verified"]
        ),
        selection_calls=calls + 1,
    )


def main(requested_budget):
    inputs = []
    for nh in [4, 8, 16]:
        for seed in [9101, 9102]:
            directory = ROOT / "trials" / trial_name(nh, seed)
            if not (directory / "summary.json").exists():
                raise ValueError(f"Wait for this trial to finish: {directory}")
            progress = list(csv.DictReader((directory / "progress.csv").open()))
            inputs.append((directory, progress))
    budget = min(requested_budget, *(int(rows[-1]["calls"]) for _, rows in inputs))
    rows = [check_prefix(directory, progress, budget) for directory, progress in inputs]
    with (ROOT / "long_width_matched_calls.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for seed, color in zip([9101, 9102], ["#236b8e", "#b56b2d"]):
        selected = [r for r in rows if r["seed"] == seed]
        ax.plot(
            range(3),
            [r["threshold_p"] for r in selected],
            "o-",
            color=color,
            lw=1,
            label=f"Seed {seed}",
        )
    ax.axhline(
        0.06345201015472414,
        color=".4",
        linestyle="--",
        lw=1,
        label="Five-input repetition reference",
    )
    ax.axhline(0.0634, color=".75", lw=0.8)
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["4 · half nv", "8 · nv", "16 · double nv"],
        xlabel="Hidden nodes nh",
        ylabel="Frozen-state p with CI ≥ 1e−7 bits",
        title=f"n=7 · incumbents within {budget:,} objective calls",
    )
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=9)
    fig.supxlabel(
        "Two paired seeds; later E12 progress is excluded from this comparison.",
        fontsize=9,
    )
    fig.savefig(ROOT / "plots/long_width_matched_calls.png", dpi=170)
    plt.close(fig)
    print(json.dumps(dict(call_budget=budget, results=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=60000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.calls)
