"""Compare robustness of saved states at fixed weights in the same n=5 problem."""

# ruff: noqa: E402
# Load frozen study sources before importing project modules.

import csv
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.nn_state import Model
from objectives import compute_ci, local_output, problem
from trial_worker import save_torch, threshold_witness
from utils.entropies import coherentInformation


def endpoint(trial_id):
    directory = ROOT / "trials" / trial_id
    cache = directory / "endpoint_model.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    summary = json.loads((directory / "summary.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    history = torch.load(
        directory / "history.pt", map_location="cpu", weights_only=False
    )
    result = dict(
        position=history["best_position"].clone(),
        problem=problem(
            config["n"], config["nh"], summary["final_p"], config.get("m", 1)
        ),
        source_trial=trial_id,
        expected_ci=summary["final_ci"],
        kind="optimizer incumbent",
    )
    del history
    gc.collect()
    save_torch(cache, result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    definitions = [
        (
            "Fixed p=0.02: CI incumbent",
            endpoint("E02_n5_fixed_p_0.02_s4101"),
            "#3978b5",
            "-",
        ),
        (
            "Fixed p=0.02: retained best",
            torch.load(
                ROOT / "trials/E02_n5_fixed_p_0.02_s4101/witness.pt", weights_only=False
            ),
            "#329daa",
            "-",
        ),
        ("Continuation from 0.02", endpoint("E01_n5_h6_p0.020_s4101"), "#dc8a26", "-"),
        ("Continuation from 0.055", endpoint("E01_n5_h6_p0.055_s4101"), "#318b64", "-"),
        (
            "Discarded scout",
            torch.load(
                ROOT
                / "trials/E02_n5_fixed_p_0.02_s4101/archive_witness_own_endpoint.pt",
                weights_only=False,
            ),
            "#8858a5",
            "-",
        ),
        (
            "Constructed reference",
            torch.load(
                ROOT / "resources/capacity_controls/n5_h6_b10.pt", weights_only=False
            ),
            "#333333",
            "--",
        ),
    ]
    pilots = [
        json.loads(path.read_text())
        for path in (ROOT / "trials").glob("E05a*/summary.json")
    ]
    valid = [row for row in pilots if row["verified"] and row["seed"] == 4101]
    if valid:
        best = max(valid, key=lambda row: row["threshold_p"])
        definitions.insert(
            -1,
            (
                "Same scout + Adam",
                torch.load(
                    ROOT / "trials" / best["id"] / "witness.pt", weights_only=False
                ),
                "#c43b43",
                "-",
            ),
        )
    grid = np.unique(
        np.r_[np.linspace(0.02, 0.067, 160), np.linspace(0.0624, 0.0636, 120), 0.02]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    rows = []
    sources = []
    for label, saved, color, style in definitions:
        model = Model(saved["problem"])
        model.setParams(saved["position"])
        with torch.no_grad():
            if "expected_ci" in saved:
                assert abs(float(compute_ci(model)) - saved["expected_ci"]) < 1e-9
            psi = model.getState()
            values = [float(coherentInformation(local_output(psi, p, 5))) for p in grid]
        bracket, _ = threshold_witness(model, saved["position"], 1e-7, tolerance=1e-8)
        threshold = bracket["threshold_p"] if bracket else None
        for ax in axes:
            ax.plot(grid, values, color=color, linestyle=style, lw=1.5, label=label)
        if threshold is not None:
            axes[1].scatter(
                threshold,
                bracket["threshold_ci"],
                facecolors="none",
                edgecolors=color,
                s=32,
                zorder=5,
            )
        rows += [dict(label=label, p=p, ci_bits=ci) for p, ci in zip(grid, values)]
        sources.append(
            dict(
                label=label,
                source=saved.get("source_trial"),
                threshold_p=threshold,
                kind=saved.get("kind", saved.get("initialization", "saved state")),
            )
        )
    for ax in axes:
        ax.axhline(0, color="black", lw=1.2)
        ax.set(xlabel="p", ylabel="CI (bits)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(title="Higher low-p CI need not survive more noise", xlim=(0.02, 0.067))
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set(
        title="Near zero CI; circles mark accepted thresholds",
        xlim=(0.0617, 0.0636),
        ylim=(-0.002, 0.003),
    )
    fig.suptitle(
        "Saved n=5, m=1, nh=6 models · seed 4101 · weights held fixed along every curve",
        fontsize=12,
    )
    output = ROOT / "plots"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "saved_state_robustness.png", dpi=160)
    plt.close(fig)
    with (output / "saved_state_curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "saved_state_sources.json").write_text(json.dumps(sources, indent=2))
    print(json.dumps(sources), flush=True)
