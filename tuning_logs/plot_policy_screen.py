"""Compare the completed E14 Adam policy screen without objective calls."""

import csv
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RECIPES = [
    ("reference", "Baseline: cap .002"),
    ("cap0.0001", "Cap .0001"),
    ("cap0.01", "Cap .01"),
    ("cap0.05", "Cap .05"),
    ("warmup25", "Warmup 25 updates"),
    ("warmup100", "Warmup 100 updates"),
    ("warmup500", "Warmup 500 updates"),
    ("target1e-07", "Target CI 1e−7"),
    ("target1e-05", "Target CI 1e−5"),
    ("target0.0001", "Target CI 1e−4"),
    ("growth1e-06", "Growth window 1e−6"),
    ("growth0.0001", "Growth window 1e−4"),
    ("fixed_p002", "Fixed p=.02"),
]


def ci_envelope(directory):
    """Take maxima at each scored p, including the gain before each p step."""
    data = list(csv.DictReader((directory / "progress.csv").open()))
    before_p = json.loads((directory / "initialization.json").read_text())["p"]
    stage = {}
    for row in data:
        p = float(row["p"])
        ci = float(row["best_ci"])
        if row["pre_p_ci"]:
            stage[before_p] = max(stage.get(before_p, -np.inf), float(row["pre_p_ci"]))
        stage[p] = max(stage.get(p, -np.inf), ci)
        before_p = p
    ps = sorted(stage)
    return ps, [stage[p] for p in ps]


def main():
    trials = [
        json.loads(p.read_text()) for p in (ROOT / "trials").glob("E14*/summary.json")
    ]
    fig, (threshold, curves) = plt.subplots(
        1, 2, figsize=(14, 7.5), layout="constrained", width_ratios=[1.2, 1]
    )
    for jitter, color in [("0", "#236b8e"), ("0.3", "#dc6b33")]:
        for i, (recipe, label) in enumerate(RECIPES):
            group = [r for r in trials if r["variant"] == f"jitter{jitter}_{recipe}"]
            if not group:
                continue
            ys = [
                i + (-0.12 if jitter == "0" else 0.12) + (r["seed"] % 3 - 1) * 0.035
                for r in group
            ]
            xs = [r["threshold_p"] if r["verified"] else 0.0622 for r in group]
            threshold.scatter(
                xs,
                ys,
                s=30,
                color=color,
                label=f"Added noise σ={jitter}" if i == 0 else None,
            )
            accepted = [x for x, r in zip(xs, group) if r["verified"]]
            if accepted:
                median = statistics.median(accepted)
                y = i + (-0.12 if jitter == "0" else 0.12)
                threshold.vlines(median, y - 0.09, y + 0.09, color=color, lw=2)
    threshold.axvline(
        0.0634, color="#c0392b", lw=1, linestyle="--", label="Goal p=.0634"
    )
    threshold.set(
        yticks=range(len(RECIPES)),
        yticklabels=[label for _, label in RECIPES],
        xlabel="Verified frozen-state p (coarse bracket)",
        title="Each seed; short bars mark medians",
        xlim=(0.0622, 0.0635),
    )
    threshold.invert_yaxis()
    threshold.ticklabel_format(axis="x", style="plain", useOffset=False)
    threshold.grid(axis="x", alpha=0.15)
    threshold.legend(fontsize=9, loc="lower left")
    selected = [
        ("reference", "Immediate, cap .002"),
        ("cap0.01", "Immediate, cap .01"),
        ("cap0.0001", "Immediate, cap .0001"),
        ("warmup25", "Warmup25"),
        ("warmup100", "Warmup100"),
        ("warmup500", "Warmup500"),
        ("fixed_p002", "Fixed p=.02"),
    ]
    for i, (recipe, label) in enumerate(selected):
        directory = ROOT / "trials" / f"E14_n5_adam_j0_{recipe}_s8102"
        if not (directory / "summary.json").exists():
            continue
        p, ci = ci_envelope(directory)
        curves.plot(
            p, ci, ".-", lw=1, ms=3, color=plt.get_cmap("tab10")(i), label=label
        )
    curves.axhline(0, color="black", lw=1)
    curves.set_yscale("symlog", linthresh=1e-6)
    curves.set_ylim(bottom=-2e-6, top=1.0)
    curves.set(
        title="Same default-start seed (8102)",
        xlabel="p used for the score",
        ylabel="Best CI at each visited p (bits)",
    )
    curves.legend(fontsize=9, loc="best")
    fig.suptitle(
        "n=5, nh=6 · Adam lr=.03 · p₀=.02 · 2,000 weight updates\nWithin each initializer only the named policy setting changes; curves include pre-step CI peaks.",
        fontsize=13,
    )
    fig.savefig(ROOT / "plots/adam_policy_screen.png", dpi=170)
    plt.close(fig)
    print(json.dumps(dict(trials=len(trials), figure="plots/adam_policy_screen.png")))


if __name__ == "__main__":
    main()
