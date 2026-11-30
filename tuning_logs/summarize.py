"""Build a compact batch dashboard from CSV logs; no objective evaluations."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent


def number(row, key, default=np.nan):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def main():
    rows = [
        json.loads(p.read_text())
        for p in sorted((ROOT / "trials").glob("*/summary.json"))
    ]
    if not rows:
        return
    valid = [r for r in rows if r["verified"] and r["threshold_p"] is not None]
    groups = {}
    for row in valid:
        key = (row["m"], row["n"])
        if key not in groups or row["threshold_p"] > groups[key]["threshold_p"]:
            groups[key] = row
    bests = []
    for (m, n), row in sorted(groups.items()):
        bests.append(
            dict(
                m=m,
                n=n,
                threshold_p=row["threshold_p"],
                ci_bits=row["threshold_ci"],
                trial=row["id"],
                nh=row["nh"],
                p_start=row["p_start"],
                origin=(
                    "transfer"
                    if row.get("embed_checkpoint")
                    else "refinement" if row.get("initial_checkpoint") else "cold"
                ),
                configuration=f"trials/{row['id']}/config.json",
                witness=f"trials/{row['id']}/witness.pt",
                status="best observed; repeats pending",
            )
        )
    with (ROOT / "best_by_n.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bests[0]))
        w.writeheader()
        w.writerows(bests)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    ax = axes[0, 0]
    primary = [r for r in valid if r["m"] == 1 and r["threshold_p"] >= 0.0627]
    initial_values = sorted(
        {row["p_start"] for row in primary if not row.get("initial_checkpoint")}
    )
    category_colors = {
        p: plt.get_cmap("tab10")(i % 10) for i, p in enumerate(initial_values)
    }
    for i, row in enumerate(primary):
        color = (
            ".5" if row.get("initial_checkpoint") else category_colors[row["p_start"]]
        )
        jitter = ((row["seed"] % 11) - 5) * 0.012
        ax.scatter(
            row["n"] + jitter,
            row["threshold_p"],
            c=[color],
            s=30,
            alpha=0.65,
            marker=(
                "D"
                if row.get("embed_checkpoint")
                else "s" if row["optimizer_type"] == "Adam" else "o"
            ),
        )
    for (m, n), row in sorted(groups.items()):
        if m == 1:
            ax.scatter(
                n, row["threshold_p"], marker="*", s=135, color="#c0392b", zorder=5
            )
    ref = ROOT / "resources/reference_states.csv"
    if ref.exists():
        reference = list(csv.DictReader(ref.open()))
        n_values = [int(r["n"]) for r in reference]
        full_repetition = [float(r["threshold_p"]) for r in reference]
        ax.plot(n_values, full_repetition, ":", c=".55", lw=1)
        ax.plot(n_values, np.maximum.accumulate(full_repetition), "--", c=".25", lw=1)
    ax.set(
        title=f"Saved thresholds ≥ .0627 (m=1: {len(primary)}/{sum(r['m']==1 for r in rows)} trials)",
        xlabel="n",
        ylabel="p with CI ≥ 1e−7 bits",
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=category_colors[p],
            label=f"Initial p={p:.4f}",
        )
        for p in initial_values
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=".5",
            label="Adam checkpoint refinement",
        ),
        Line2D(
            [],
            [],
            marker="*",
            linestyle="",
            color="#c0392b",
            label="Best observed per n (all starts)",
        ),
    ]
    if ref.exists():
        handles += [
            Line2D(
                [],
                [],
                linestyle="--",
                color=".25",
                label="Best embedded repetition reference",
            ),
            Line2D(
                [], [], linestyle=":", color=".55", label="Full-n repetition reference"
            ),
            Line2D(
                [],
                [],
                marker="D",
                linestyle="",
                color=".4",
                label="Transfer from smaller n",
            ),
            Line2D([], [], marker="s", linestyle="", color=".4", label="Adam"),
        ]
    ax.legend(handles=handles, fontsize=7, loc="best")
    selected = []
    # Compare starts at n=5 before later experiments, then show its best variants.
    pool = [r for r in rows if r["m"] == 1 and r["n"] == 5]
    if not pool:
        pool = [r for r in rows if r["m"] == 1 and r["n"] == 3]
    if not pool:
        pool = rows
    for variant in sorted(
        {(r["experiment"], r.get("variant", "baseline"), r["p_start"]) for r in pool}
    ):
        candidates = [
            r
            for r in pool
            if (r["experiment"], r.get("variant", "baseline"), r["p_start"]) == variant
        ]
        selected.append(max(candidates, key=lambda r: r["threshold_p"] or 0))
    selected = selected[-8:]
    report_config = ROOT / "report_curves.json"
    if report_config.exists():
        by_id = {row["id"]: row for row in rows}
        selected = [
            dict(by_id[item["id"]], plot_label=item["label"])
            for item in json.loads(report_config.read_text())
            if item["id"] in by_id
        ]
    ax = axes[0, 1]
    schedule = axes[1, 0]
    for index, row in enumerate(selected):
        path = ROOT / "trials" / row["id"] / "progress.csv"
        data = list(csv.DictReader(path.open()))
        stage = {}
        initialization = ROOT / "trials" / row["id"] / "initialization.json"
        before_p = (
            json.loads(initialization.read_text())["p"]
            if initialization.exists()
            else row["p_start"]
        )
        for point in data:
            p = number(point, "p")
            ci = number(point, "best_ci")
            pre_ci = number(point, "pre_p_ci")
            # Include the CI gain which TRIGGERED a p change, at its old p.
            if np.isfinite(pre_ci):
                stage[before_p] = max(stage.get(before_p, -np.inf), pre_ci)
            stage[p] = max(stage.get(p, -np.inf), ci)
            before_p = p
        p = np.array(sorted(stage))
        ci = np.array([stage[x] for x in p])
        label = (
            f"{row['experiment']} {row.get('variant','base')}, p₀={row['p_start']:.4f}"
        )
        label = row.get("plot_label", label)
        if not row["verified"]:
            label += " (no accepted state)" if "no accepted" not in label else ""
        color = plt.get_cmap("tab10")(index)
        ax.plot(p, ci, lw=1, label=label, color=color)
        nonnegative = ci >= 0
        ax.scatter(p[nonnegative], ci[nonnegative], s=9, marker="o", color=color)
        ax.scatter(
            p[~nonnegative],
            ci[~nonnegative],
            s=16,
            marker="x",
            color=color,
            linewidths=0.8,
        )
        seconds = np.array([number(d, "active_seconds") for d in data])
        ps = np.array([number(d, "p") for d in data])
        schedule.plot(
            seconds / 60,
            ps,
            lw=1.2,
            color=color,
            label=label,
            linestyle="-" if row["verified"] else "--",
        )
        accepted = [
            i for i, point in enumerate(data) if number(point, "best_ci") >= 1e-7
        ]
        if accepted:
            last = max(accepted, key=lambda i: (ps[i], i))
            schedule.scatter(
                seconds[last] / 60,
                ps[last],
                facecolors="none",
                edgecolors="#c0392b",
                s=35,
                zorder=6,
            )
        else:
            schedule.scatter(
                seconds[-1] / 60, ps[-1], marker="x", color=color, s=35, zorder=6
            )
    ax.axhline(0, color="black", lw=1)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set(
        title=f"Best CI at each visited p (n={selected[0]['n']})",
        xlabel="p",
        ylabel="CI (bits; symmetric log near zero)",
    )
    ax.legend(fontsize=7, loc="best")
    schedule.set(
        title="Continuation over actual training time",
        xlabel="Minutes within trial",
        ylabel="p",
    )
    ax = axes[1, 1]
    resource = ROOT / "resources/resource_measurements.csv"
    if resource.exists():
        measured = list(csv.DictReader(resource.open()))
        for method in ("joint", "local"):
            data = sorted(
                [
                    r
                    for r in measured
                    if r["status"] == "ok"
                    and r["m"] == "1"
                    and r["threads"] == "1"
                    and r["method"] == method
                ],
                key=lambda r: int(r["n"]),
            )
            ax.plot(
                [int(r["n"]) for r in data],
                [number(r, "value_seconds") for r in data],
                "o-",
                label=method + " channel",
            )
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    ax.set(
        title="Measured cost of one CI value",
        xlabel="n (m=1)",
        ylabel="Seconds, log scale",
    )
    now = datetime.now(timezone.utc)
    fig.suptitle(
        f"Tuning progress · {len(rows)} completed trials · {now:%H:%M UTC}\n"
        "Points show saved thresholds in the displayed range; curves show selected runs. Hollow red: accepted p; ×: no accepted state.",
        fontsize=12,
    )
    out = ROOT / "plots"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "tuning_summary.png", dpi=160)
    plt.close(fig)
    (ROOT / "summary.json").write_text(
        json.dumps(
            dict(
                updated_utc=now.isoformat(),
                completed_trials=len(rows),
                verified_trials=len(valid),
                best_by_n=bests,
                actual_training_seconds=sum(r["training_seconds"] for r in rows),
                objective_calls=sum(
                    r["training_calls"] + r["validation_calls"] for r in rows
                ),
            ),
            indent=2,
        )
    )
    print(
        json.dumps(
            dict(
                completed=len(rows),
                best_by_n=[(r["n"], r["threshold_p"]) for r in bests],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
