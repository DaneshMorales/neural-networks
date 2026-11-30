"""Plot saved-state records against real study time, plus worker activity.

Uses the original 1e-6 trial brackets at completion time. Later fine validation
belongs in the final table; it is not plotted as extra optimization progress.
Transfers are excluded from cold-search records. Local checkpoint finishing is
shown separately. The last 45 minutes are reserved for validation/reporting.
"""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    session = json.loads((ROOT / "session.json").read_text())
    started = datetime.fromisoformat(session["started_utc"]).timestamp()
    now = datetime.now(timezone.utc).timestamp()

    def hour(iso):
        return (datetime.fromisoformat(iso).timestamp() - started) / 3600

    trials = [
        json.loads(p.read_text()) for p in (ROOT / "trials").glob("*/summary.json")
    ]
    trials.sort(key=lambda r: r["completed_utc"])
    fig, (records, activity) = plt.subplots(
        2, 1, figsize=(12, 8), layout="constrained", height_ratios=[2, 1]
    )
    points = []
    for n in sorted({r["n"] for r in trials if r["m"] == 1}):
        color = plt.get_cmap("tab10")((n - 1) % 10)
        for allow_finish in [False, True]:
            rows = [
                r
                for r in trials
                if r["n"] == n
                and r["m"] == 1
                and r["verified"]
                and not r.get("embed_checkpoint")
                and (allow_finish or not r.get("initial_checkpoint"))
            ]
            if not rows:
                continue
            times = [hour(r["completed_utc"]) for r in rows]
            scores = np.maximum.accumulate([r["threshold_p"] for r in rows])
            records.step(
                times + [min(8, (now - started) / 3600)],
                list(scores) + [scores[-1]],
                where="post",
                color=color,
                lw=1.5 if not allow_finish else 1,
                linestyle="--" if allow_finish else "-",
                label=f"n={n}" if not allow_finish else None,
            )
            if not allow_finish:
                previous = 0.0
                for r, t, p in zip(rows, times, scores):
                    if p > previous:
                        points.append(
                            dict(
                                id=r["id"],
                                n=n,
                                hours_from_start=t,
                                coarse_threshold_p=p,
                            )
                        )
                    previous = p
    records.set(
        title="Best saved threshold as the study ran (m=1)",
        ylabel="p with CI ≥ 1e−7 bits",
        ylim=(0.0627, 0.06348),
    )
    records.ticklabel_format(axis="y", style="plain", useOffset=False)
    records.legend(ncol=7, loc="lower right", fontsize=9)
    records.text(
        0.01,
        0.12,
        "Solid: cold searches   ·   Dashed: also allow local checkpoint finishing\nDirect constructions and transfers excluded; brackets have 1e−6 resolution.",
        transform=records.transAxes,
        va="bottom",
        fontsize=9,
    )
    bins = np.arange(0, 8.25, 0.25)
    counts, _ = np.histogram([hour(r["completed_utc"]) for r in trials], bins=bins)
    activity.bar(
        bins[:-1],
        counts,
        width=0.245,
        align="edge",
        color=".75",
        label="Completed trials / 15 minutes",
    )
    activity.set(
        xlabel="Hours since study start (06:00:18 UTC)",
        ylabel="Completed trials / 15 min",
    )
    worker_axis = activity.twinx()
    worker_axis.set(
        ylabel="Active workers (5-minute mean)", ylim=(-0.1, 2.6), yticks=[0, 1, 2]
    )
    events = [
        json.loads(line) for line in (ROOT / "events.jsonl").read_text().splitlines()
    ]
    # The planned controller replacement occurred after one summary was saved
    # but before its completion event was emitted. Infer only that missing end.
    ended = {
        e["id"]
        for e in events
        if e["event"] in ("trial_completed", "trial_failed", "worker_terminated")
    }
    for trial in trials:
        if trial["id"] not in ended:
            events.append(
                dict(
                    event="trial_completed", id=trial["id"], utc=trial["completed_utc"]
                )
            )
    events.sort(key=lambda e: datetime.fromisoformat(e["utc"]).timestamp())
    active = set()
    times = [0.0]
    levels = [0]
    for event in events:
        if event["event"] == "trial_started":
            active.add(event["id"])
        elif event["event"] in ("trial_completed", "trial_failed", "worker_terminated"):
            active.discard(event["id"])
        else:
            continue
        times.append(hour(event["utc"]))
        levels.append(len(active))
    times.append(min(8, (now - started) / 3600))
    levels.append(len(active))
    # Hundreds of near-instant exit/launch transitions become a solid picket
    # fence at this scale. Integrate their actual durations in five-minute bins;
    # do not count the unobserved remainder of the current bin as idle time.
    utilization = []
    observed_end = min(8, (now - started) / 3600)
    for left in np.arange(0, observed_end, 1 / 12):
        right = min(left + 1 / 12, observed_end)
        worker_hours = sum(
            max(0, min(end, right) - max(begin, left)) * level
            for begin, end, level in zip(times, times[1:], levels)
        )
        utilization.append(
            dict(
                hours_from_start=left,
                interval_end_hours=right,
                mean_active_workers=worker_hours / (right - left),
            )
        )
    if utilization:
        worker_axis.step(
            [r["hours_from_start"] for r in utilization] + [observed_end],
            [r["mean_active_workers"] for r in utilization]
            + [utilization[-1]["mean_active_workers"]],
            where="post",
            color="#236b8e",
            lw=1.2,
        )
        with (ROOT / "worker_utilization_5min.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(utilization[0]))
            writer.writeheader()
            writer.writerows(utilization)
    for ax in [records, activity]:
        for h in range(1, 8):
            ax.axvline(h, color=".8", lw=0.6, zorder=0)
        ax.axvspan(7.25, 8, color=".92", zorder=0)
        ax.set_xlim(0, 8)
        ax.grid(axis="y", alpha=0.15)
    activity.text(
        7.28, max(1, max(counts)) * 0.7, "Verification\nand handover", fontsize=9
    )
    fig.suptitle(
        f"{len(trials)} completed trials · elapsed {(now-started)/3600:.2f} / 8 hours",
        fontsize=14,
    )
    fig.savefig(ROOT / "plots/study_progress.png", dpi=170)
    plt.close(fig)
    with (ROOT / "study_threshold_records.csv").open("w", newline="") as f:
        if points:
            w = csv.DictWriter(f, fieldnames=list(points[0]))
            w.writeheader()
            w.writerows(points)
    print(json.dumps(dict(trials=len(trials), record_improvements=len(points))))


if __name__ == "__main__":
    main()
