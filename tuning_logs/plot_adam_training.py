"""Plot a completed Adam continuation run and every recorded parameter gradient.

CI before/after continuation uses the two actual p contexts. Gradients are
signed dCI/dtheta at pre-update weights, including every weight and bias.
No epoch or gradient row is sampled away; rendering happens after training.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def plot(directory, output):
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    config = saved["config"]
    records = saved["adam_history"]
    progress = list(csv.DictReader((directory / "progress.csv").open()))
    epochs = np.array([int(row["epoch"]) for row in progress])
    post = np.array([float(row["best_ci"]) for row in progress])
    pre = np.array([row["best_objective"] for row in saved["history"]])
    p_values = np.array([float(row["p"]) for row in progress])
    gradients = torch.stack([row["gradients"] for row in records]).double().numpy().T
    if gradients.shape[1] != len(epochs):
        raise ValueError("Every epoch must have a saved gradient record.")
    initial = next(
        (row for row in saved["continuation_history"] if row["event"] == "initial"),
        None,
    )
    score_epochs, before_curve, after_curve = epochs, pre, post
    if initial is not None and initial["ci"] is not None:
        score_epochs = np.r_[0, epochs]
        before_curve, after_curve = (
            np.r_[initial["ci"], pre],
            np.r_[initial["ci"], post],
        )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    ax = axes[0, 0]
    ax.plot(
        score_epochs, before_curve, lw=0.8, color="#236b8e", label="Before p change"
    )
    ax.plot(
        score_epochs, after_curve, lw=0.8, color="#b56b2d", label="After continuation"
    )
    ax.axhline(0, color="black", lw=1)
    ax.set_yscale("symlog", linthresh=1e-6)
    lowest = min(0, float(before_curve.min()), float(after_curve.min()))
    ax.set_ylim(
        lowest - max(2e-7, abs(lowest) * 0.15),
        max(before_curve.max(), after_curve.max()) * 1.2,
    )
    ax.set(title="CI at each update", xlabel="Epoch", ylabel="CI (bits; symlog)")
    ax.set_title("CI at each update", pad=26)
    ax.legend(
        fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False
    )
    zoom = ax.inset_axes([0.5, 0.52, 0.47, 0.43])
    zoom.plot(score_epochs, before_curve, lw=0.6, color="#236b8e")
    zoom.plot(score_epochs, after_curve, lw=0.6, color="#b56b2d")
    zoom.axhline(0, color="black", lw=0.8)
    zoom.set(title="Near zero", ylim=(-1e-7, 2e-6))
    zoom.tick_params(labelsize=7)
    zoom.title.set_fontsize(8)

    ax = axes[0, 1]
    stages = sorted(saved["stage_best"].values(), key=lambda row: row["p"])
    x, y = [row["p"] for row in stages], [row["ci"] for row in stages]
    ax.plot(x, y, lw=0.8, color="#236b8e")
    for p, ci in zip(x, y):
        ax.scatter(p, ci, marker="x" if ci < 0 else "o", s=12, color="#236b8e")
    ax.axhline(0, color="black", lw=1)
    ax.set_yscale("symlog", linthresh=1e-6)
    lowest = min(0, min(y))
    ax.set_ylim(lowest - max(2e-7, abs(lowest) * 0.15), max(y) * 1.2)
    ax.set(title="Highest CI seen at each p", xlabel="p", ylabel="CI (bits; symlog)")

    ax = axes[1, 0]
    initial_p = (saved.get("initialization_info") or {}).get("p", config["p_start"])
    ax.plot(np.r_[0, epochs], np.r_[initial_p, p_values], lw=1, color="#236b8e")
    accepted = np.flatnonzero(post >= 1e-7)
    if len(accepted):
        last = max(accepted, key=lambda index: (p_values[index], index))
        ax.scatter(
            epochs[last],
            p_values[last],
            s=65,
            facecolor="none",
            edgecolor="#c0392b",
            lw=1.5,
        )
    ax.set(
        title="Actual continuation schedule",
        xlabel="Epoch",
        ylabel="p (hollow red: highest accepted visit)",
    )

    ax = axes[1, 1]
    limit = max(float(np.abs(gradients).max()), 1e-7)
    norm = SymLogNorm(linthresh=1e-7, vmin=-limit, vmax=limit)
    raster = ax.imshow(
        gradients,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=norm,
        extent=(epochs[0] - 0.5, epochs[-1] + 0.5, -0.5, gradients.shape[0] - 0.5),
    )
    info = saved["parameter_info"]
    for row in info[:-1]:
        ax.axhline(row["stop"] - 0.5, color=".3", lw=0.5)
    ax.set_yticks(
        [(row["start"] + row["stop"] - 1) / 2 for row in info],
        [row["name"] for row in info],
        fontsize=8,
    )
    ax.set(
        title=f"All {gradients.shape[0]} flattened gradients",
        xlabel="Epoch",
        ylabel="Parameter tensor (all coordinates included)",
    )
    fig.colorbar(raster, ax=ax, label="Signed dCI/dθ (symlog)")
    fig.suptitle(
        f"{config['id']} · m={config['m']}, n={config['n']}, nh={config['nh']}",
        fontsize=13,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                source=str(directory),
                epochs=len(epochs),
                gradient_coordinates=gradients.shape[0],
                tensors=[row["name"] for row in info],
                gradient_magnitudes=[
                    dict(
                        name=row["name"],
                        maximum_absolute=float(
                            np.abs(gradients[row["start"] : row["stop"]]).max()
                        ),
                        mean_absolute=float(
                            np.abs(gradients[row["start"] : row["stop"]]).mean()
                        ),
                    )
                    for row in info
                ],
                sampling=False,
                gradient_context="pre-update weights and p; signed dCI/dtheta",
                color_scale="full signed range; symlog linear region ±1e-7",
            ),
            indent=2,
        )
    )
    print(
        json.dumps(
            dict(
                figure=str(output),
                epochs=len(epochs),
                gradient_coordinates=gradients.shape[0],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "plots/recommended_adam_training.png"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    plot(args.trial, args.output)
