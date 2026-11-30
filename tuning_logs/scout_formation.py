"""Show how local improvement made a real winning scout survive larger p.

All curves hold weights fixed. This is saved-history analysis, not new training.
The cached scout score is checked before drawing its later-p counterfactuals.
"""

# ruff: noqa: E402
# Load frozen study sources before importing project modules.

import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.nn_state import Model
from objectives import compute_ci
from trial_worker import save_torch, threshold_witness, write_json


def main():
    started = time.perf_counter()
    torch.set_num_threads(1)
    directory = ROOT / "trials/E03_n5_bounds_20_s4102"
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    record = saved["history"][2282]
    assert record["epoch"] == 2283
    lineage = int(record["site_ids"][record["best_site"]])
    samples = record["evaluations"]
    index = next(
        i
        for i, (kind, ident) in enumerate(zip(samples["kinds"], samples["site_ids"]))
        if kind == "scout" and int(ident) == lineage
    )
    raw = samples["positions"][index]
    parent = torch.load(
        ROOT / "validation/E03_n5_bounds_20_s4102/witness.pt",
        map_location="cpu",
        weights_only=False,
    )
    finished = torch.load(
        ROOT / "trials/E05b_n5_best_bee_lr0.03/prefixes/epoch_300/witness.pt",
        map_location="cpu",
        weights_only=False,
    )
    local = saved["history"][2300]
    assert (
        local["epoch"] == 2301 and int(local["site_ids"][local["best_site"]]) == lineage
    )
    stages = [
        ("New scout, epoch 2283", raw),
        ("After foraging, epoch 2301", local["best_position"]),
        ("Saved Bee winner", parent["position"]),
        ("After 300 Adam updates", finished["position"]),
    ]
    model = Model(parent["problem"])
    model.setParams(raw)
    model.problemConfig["p"] = record["p"]
    with torch.no_grad():
        recomputed = float(compute_ci(model))
    error = abs(recomputed - float(samples["objectives"][index]))
    assert error < 1e-12
    output = ROOT / "resources/scout_formation"
    output.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.06334, 0.06347, 180)
    rows = []
    curves = []
    for number, (label, position) in enumerate(stages):
        model.setParams(position)
        values = []
        with torch.no_grad():
            for p in grid:
                model.problemConfig["p"] = float(p)
                values.append(float(compute_ci(model)))
            at_starts = {}
            for p in [0.06338, 0.0634]:
                model.problemConfig["p"] = p
                at_starts[p] = float(compute_ci(model))
        witness, _ = threshold_witness(model, position, 1e-7, tolerance=1e-8)
        witness.update(
            problem=dict(parent["problem"], p=witness["threshold_p"]),
            source_trial=f"scout_stage_{number}",
            parent_trial=directory.name,
            stage_label=label,
        )
        save_torch(output / f"stage_{number}.pt", witness)
        rows.append(
            dict(
                stage=number,
                label=label,
                threshold_p=witness["threshold_p"],
                ci_at_006338=at_starts[0.06338],
                ci_at_00634=at_starts[0.0634],
            )
        )
        curves.append((label, values))
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    fig.suptitle(
        "n=5, nh=6, seed 4102 · one observed scout and its refinement", fontsize=12
    )
    for i, (label, values) in enumerate(curves):
        ax.plot(grid, values, label=label, lw=1.7, color=plt.get_cmap("tab10")(i))
    ax.axhline(0, color="black", lw=1)
    for p in [0.06338, 0.0634]:
        ax.axvline(p, color=".6", ls=":", lw=1)
    ax.set(
        title="A promising scout needed refinement before it survived p=.0634",
        xlabel="p (weights held fixed for each curve)",
        ylabel="CI (bits)",
    )
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.15)
    fig.savefig(ROOT / "plots/scout_formation.png", dpi=170)
    plt.close(fig)
    with (output / "stages.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(
        output / "analysis.json",
        dict(
            source_trial=directory.name,
            source_epoch=2283,
            source_lineage=lineage,
            cached_ci=float(samples["objectives"][index]),
            recomputed_ci=recomputed,
            extraction_error=error,
            stages=rows,
            analysis_seconds=time.perf_counter() - started,
        ),
    )
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
