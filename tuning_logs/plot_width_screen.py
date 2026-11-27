"""Summarize the declared width screen, including exactly reused trials.

Show each seed and its median. All runs use absolute local radius 1; the plotted
width comparison therefore includes the larger total move in more dimensions.
The reference is the best direct repetition state with k<=n, embedded if needed.
"""

import csv
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    settings = list(csv.DictReader((ROOT / "width_screen.csv").open()))
    for row in settings:
        row["cohort"] = "initial"
    # Add only exact width follow-ups: same p, bounds, radius and time budget.
    for source in sorted((ROOT / "trials").glob("*/config.json")):
        config = json.loads(source.read_text())
        followup = (
            config["experiment"] in ("E06d", "E06e")
            or config["experiment"] == "E06a"
            and config["optimizer"]["max_param_value"] == 20
        )
        if not followup:
            continue
        prototype = next(
            row
            for row in settings
            if int(row["n"]) == config["n"]
            and int(row["nh"]) == config["nh"]
            and float(row["bounds"]) == 20
            and row["cohort"] == "initial"
        )
        assert float(prototype["p_start"]) == config["p_start"]
        assert float(prototype["max_seconds"]) == config["max_seconds"]
        extra = dict(
            prototype,
            seed=config["seed"],
            run_id=config["id"],
            reused=False,
            source_experiment=config["experiment"],
            cohort="follow-up",
        )
        settings.append(extra)
    reference = list(csv.DictReader((ROOT / "resources/reference_states.csv").open()))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5), layout="constrained")
    rows = []
    for n, ax in zip(range(1, 8), axes.flat):
        selected = [s for s in settings if int(s["n"]) == n]
        widths = sorted({int(s["nh"]) for s in selected})
        groups = {}
        for s in selected:
            path = ROOT / "trials" / s["run_id"] / "summary.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            bound = float(s["bounds"])
            nh = int(s["nh"])
            index = widths.index(nh)
            x = (
                index
                + (-0.12 if bound == 10 else 0.12)
                + (int(s["seed"]) % 7 - 3) * 0.018
            )
            value = result["threshold_p"] if result["verified"] else None
            color = "#236b8e" if bound == 20 else "#dc6b33"
            ax.scatter(
                x,
                value if value is not None else 0.06275,
                color=color,
                marker=(
                    ("^" if s["cohort"] == "follow-up" else "o")
                    if value is not None
                    else "x"
                ),
                s=30,
            )
            groups.setdefault((nh, bound), []).append(result)
            rows.append(
                dict(
                    **s,
                    completed=True,
                    verified=result["verified"],
                    threshold_p=value,
                    epochs=result["epochs"],
                    calls=result["training_calls"],
                    seconds=result["training_seconds"],
                )
            )
        for (nh, bound), values in groups.items():
            accepted = [v["threshold_p"] for v in values if v["verified"]]
            if accepted:
                x = widths.index(nh) + (-0.12 if bound == 10 else 0.12)
                ax.hlines(
                    statistics.median(accepted),
                    x - 0.09,
                    x + 0.09,
                    colors="#236b8e" if bound == 20 else "#dc6b33",
                    lw=2.5,
                )
        lower = max(float(r["threshold_p"]) for r in reference if int(r["n"]) <= n)
        ax.axhline(lower, color=".4", linestyle="--", lw=1)
        ax.set(
            title=f'n={n}: {sum(int(r["n"])==n for r in rows)}/{len(selected)} complete',
            xlabel="Hidden nodes nh",
            ylabel="p with CI ≥ 1e−7 bits",
            xticks=range(len(widths)),
            xticklabels=[str(h) for h in widths],
            ylim=(0.06273, 0.06348),
        )
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", alpha=0.15)
    info = axes.flat[-1]
    info.axis("off")
    info.text(
        0,
        1,
        "Width screen · m=1\n\nBlue: bounds ±20\nOrange: bounds ±10\nDot: original two seeds\nTriangle: three added seeds\n(where shown)\nBar: median of accepted seeds\nx at bottom: no accepted state\n\nDashed: best direct repetition\nreference using at most n inputs.\n\nConstant absolute radius = 1.\nTime budgets: 30–180 s/run.\nFull run IDs and cohorts:\nwidth_all_seeds.csv",
        va="top",
        fontsize=10,
        linespacing=1.4,
    )
    fig.suptitle("Cold Bee width screen with additional seed checks", fontsize=14)
    (ROOT / "plots").mkdir(exist_ok=True)
    fig.savefig(ROOT / "plots/width_screen.png", dpi=170)
    plt.close(fig)
    if rows:
        for filename, cohort_rows in [
            ("width_results.csv", [r for r in rows if r["cohort"] == "initial"]),
            ("width_all_seeds.csv", rows),
        ]:
            with (ROOT / filename).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(cohort_rows)
    print(json.dumps(dict(completed=len(rows), planned=len(settings))))


if __name__ == "__main__":
    main()
