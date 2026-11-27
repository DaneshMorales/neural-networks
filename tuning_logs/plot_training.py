"""Plot every recorded Bee candidate for one saved trial, without training.

Candidate/site CI uses the p at that optimizer update, BEFORE its continuation
step. The schedule and post-step markers show the actual rescored p changes.
No epochs or candidates are sampled away. Colors follow individual site IDs;
unaffiliated scouts are gray. Old site histories remain visible after replacement/restart.
"""

import argparse
import colorsys
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def site_color(identifier):
    return colorsys.hsv_to_rgb((int(identifier) * 0.61803398875) % 1, 0.58, 0.72)


def plot(directory, output):
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    records = saved["history"]
    config = saved["config"]
    if not records or "evaluations" not in records[0]:
        raise ValueError("This figure expects a completed Bee trial with evaluations.")
    points, tracks = [], {}
    for record in [saved["initial_state"]] + records:
        epoch = record["epoch"]
        samples = record.get("evaluations", {})
        for ci, kind, identifier in zip(
            samples.get("objectives", []),
            samples.get("kinds", []),
            samples.get("site_ids", []),
        ):
            points.append((epoch, float(ci), kind != "scout", int(identifier)))
        for identifier, ci in zip(record["site_ids"], record["site_objectives"]):
            tracks.setdefault(int(identifier), []).append((epoch, float(ci)))
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    colors = [site_color(p[3]) if p[2] else (0.62, 0.62, 0.62) for p in points]
    epochs = [r["epoch"] for r in records]
    ci = [r["best_objective"] for r in records]
    p = [r["p"] for r in records]
    steps = saved["p_history"]
    progress = list(csv.DictReader((directory / "progress.csv").open()))
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    for ax in axes[0]:
        ax.scatter(x, y, c=colors, s=2, alpha=0.35, linewidths=0, rasterized=True)
        for identifier, values in tracks.items():
            ax.plot(
                *np.array(values).T, color=site_color(identifier), lw=0.7, alpha=0.8
            )
        ax.plot(epochs, ci, color="black", lw=1.2, label="Best CI before p step")
        ax.axhline(0, color="black", lw=1)
        ax.set(xlabel="Epoch", ylabel="CI (bits)")
    axes[0, 0].set_yscale("symlog", linthresh=1e-5)
    axes[0, 0].set_title(
        f"All {len(points):,} evaluated candidates; retained-site histories"
    )
    axes[0, 1].set(title="Same candidates, near zero", ylim=(-1e-5, 2e-5))
    legend = [
        Line2D(
            [],
            [],
            marker=".",
            linestyle="",
            color=".6",
            label="Unaffiliated global scout",
        ),
        Line2D(
            [],
            [],
            marker=".",
            linestyle="",
            color=site_color(1),
            label="Site trials: stable site-ID color",
        ),
        Line2D(
            [],
            [],
            color=site_color(1),
            lw=0.8,
            label="Retained site ID (past histories kept)",
        ),
        Line2D([], [], color="black", lw=1.2, label="Best CI before p step"),
    ]
    axes[0, 0].legend(handles=legend, fontsize=8, loc="best")
    schedule = axes[1, 0]
    actual_p = np.array([float(r["p"]) for r in progress])
    actual_ci = np.array([float(r["best_ci"]) for r in progress])
    schedule.plot(epochs, actual_p, lw=1.3, color="#236b8e")
    accepted = np.flatnonzero(actual_ci >= 1e-7)
    if len(accepted):
        i = max(accepted, key=lambda j: (actual_p[j], j))
        schedule.scatter(
            epochs[i], actual_p[i], s=70, facecolor="none", edgecolor="#c0392b", lw=1.5
        )
    schedule.set(
        title="Actual continuation schedule",
        xlabel="Epoch",
        ylabel="p after update / continuation",
    )
    ax = axes[1, 1]
    ax.plot(
        p,
        ci,
        ".-",
        ms=2,
        lw=0.8,
        color="#236b8e",
        label="Update winner, before p change",
    )
    if steps:
        ax.scatter(
            [s["p_after"] for s in steps],
            [s["ci_after"] for s in steps],
            marker=".",
            s=6,
            color="#c0392b",
            label="Rescored after p change",
            zorder=3,
        )
    ax.axhline(0, color="black", lw=1)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set(title="CI versus the p used for that score", xlabel="p", ylabel="CI (bits)")
    ax.legend(fontsize=8)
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
                all_evaluation_count=len(points),
                site_histories=len(tracks),
                epochs=len(records),
                epoch_sampling=False,
                candidate_sampling=False,
                score_context="pre-continuation update; p panel uses post-continuation values",
            ),
            indent=2,
        )
    )
    print(
        json.dumps(
            dict(figure=str(output), candidates=len(points), site_histories=len(tracks))
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "plots/bee_training.png")
    args = parser.parse_args()
    torch.set_num_threads(1)
    plot(args.trial, args.output)
