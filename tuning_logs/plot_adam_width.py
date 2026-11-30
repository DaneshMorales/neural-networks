"""Plot the completed matched n=5 Adam width comparison, including reused controls.

Run refine_retained_pool.py on the successful E17/E21 trials first. This figure
uses those 1e-8 brackets; failed searches remain in the ten-seed denominator.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    rows = []
    for nh in [3, 6, 12]:
        for seed in range(10001, 10011):
            trial = (
                f"E17_n5_default_cap01_s{seed}"
                if nh == 6
                else f"E21_n5_adam_nh{nh}_s{seed}"
            )
            directory = ROOT / "trials" / trial
            summary = json.loads((directory / "summary.json").read_text())
            check = (
                json.loads((directory / "fine_pool_check.json").read_text())
                if summary["verified"]
                else {}
            )
            p = check.get("fine_pool_p")
            rows.append(
                dict(
                    id=trial,
                    nh=nh,
                    seed=seed,
                    parameters=2 * (nh * 6 + 6 + nh),
                    threshold_p=p,
                    reached_p00634=p is not None and p >= 0.0634,
                    training_seconds=summary["training_seconds"],
                    epochs=summary["epochs"],
                    source="reused E17 control" if nh == 6 else "new E21 run",
                )
            )
    with (ROOT / "adam_width_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained")
    colors = ["#236b8e", "#20876c", "#8b5ca6"]
    for seed in range(10001, 10011):
        selected = [
            r for r in rows if r["seed"] == seed and r["threshold_p"] is not None
        ]
        axes[0].plot(
            [[3, 6, 12].index(r["nh"]) + (seed - 10005.5) * 0.018 for r in selected],
            [r["threshold_p"] for r in selected],
            color=".82",
            lw=0.6,
            zorder=1,
        )
    counts = []
    for x, (nh, color) in enumerate(zip([3, 6, 12], colors)):
        selected = [r for r in rows if r["nh"] == nh]
        counts.append(sum(r["reached_p00634"] for r in selected))
        for row in selected:
            horizontal = x + (row["seed"] - 10005.5) * 0.018
            if row["threshold_p"] is None:
                axes[0].scatter(
                    horizontal,
                    0.025,
                    marker="x",
                    color=color,
                    transform=axes[0].get_xaxis_transform(),
                )
            else:
                axes[0].scatter(
                    horizontal, row["threshold_p"], s=28, color=color, zorder=2
                )
            axes[1].scatter(horizontal, row["training_seconds"], s=28, color=color)
    reference = 0.06345201015472414
    axes[0].axhline(
        reference,
        color=".4",
        linestyle="--",
        lw=1,
        label="Five-input repetition reference",
    )
    valid = [r["threshold_p"] for r in rows if r["threshold_p"] is not None]
    if min(valid) < 0.0634:
        axes[0].axhline(0.0634, color=".75", lw=0.8)
    axes[0].set(
        title="Frozen-state thresholds; 1e−8 brackets", ylabel="p with CI ≥ 1e−7 bits"
    )
    axes[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[1].set(
        title="Actual training cost",
        ylabel="Training seconds (startup/checks separate)",
    )
    for ax in axes:
        ax.set(
            xticks=[0, 1, 2],
            xticklabels=["3 · half nv", "6 · nv", "12 · double nv"],
            xlabel="Hidden nodes nh",
            xlim=(-0.4, 2.4),
        )
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_xticklabels(
        [
            f"{label}\n{count}/10 ≥ .0634"
            for label, count in zip(["3 · half nv", "6 · nv", "12 · double nv"], counts)
        ]
    )
    fig.suptitle("Adam widths · m=1, n=5 · same ten seeds · 2,000 updates", fontsize=13)
    fig.supxlabel(
        "p start=.02 · lr=.03 · p-step cap=.01 · no warmup · nh=6 reuses E17; timing batches differ\nThin lines pair seeds. Dashed: five-input reference. × at axis foot: no accepted witness.",
        fontsize=9,
    )
    fig.savefig(ROOT / "plots/adam_width_screen.png", dpi=170)
    plt.close(fig)
    print(
        json.dumps(
            dict(observations=len(rows), hits_by_nh=dict(zip([3, 6, 12], counts)))
        )
    )


if __name__ == "__main__":
    main()
