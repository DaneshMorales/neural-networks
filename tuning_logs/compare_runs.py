"""Group completed trials without loading tensor histories or running CI."""

import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def key(row):
    return (
        row["experiment"],
        row.get("variant", "baseline"),
        row.get("m", 1),
        row["n"],
        row["nh"],
        row["p_start"],
    )


if __name__ == "__main__":
    planned = json.loads((ROOT / "queue.json").read_text())
    trials = [
        json.loads(path.read_text())
        for path in (ROOT / "trials").glob("*/summary.json")
    ]
    groups = {}
    for trial in trials:
        groups.setdefault(key(trial), []).append(trial)
    goals = json.loads((ROOT / "threshold_goals.json").read_text())["goal_by_n"]
    rows = []
    for setting, members in sorted(groups.items()):
        valid = [trial["threshold_p"] for trial in members if trial["verified"]]
        trained = [
            trial["threshold_p"]
            for trial in members
            if trial["verified"] and trial["max_training_ci"] >= 1e-7
        ]
        expected = sum(
            key(config) == setting and not config.get("disabled", False)
            for config in planned
        )
        experiment, variant, m, n, nh, p = setting
        goal = goals[str(n)]
        goal_hits = sum(t["verified"] and t["threshold_p"] >= goal for t in members)
        rows.append(
            dict(
                experiment=experiment,
                variant=variant,
                m=m,
                n=n,
                nh=nh,
                p_start=p,
                completed=len(members),
                planned=expected,
                verified_witnesses=len(valid),
                valid_witness_rate=len(valid) / len(members),
                trials_with_positive_training_ci=sum(
                    t["max_training_ci"] >= 1e-7 for t in members
                ),
                problem_threshold_goal=goal,
                trials_reaching_problem_goal=goal_hits,
                problem_goal_rate=goal_hits / len(members),
                positive_training_rate=sum(
                    t["max_training_ci"] >= 1e-7 for t in members
                )
                / len(members),
                trials_reaching_p00634=sum(
                    t["verified"] and t["threshold_p"] >= 0.0634 for t in members
                ),
                median_threshold_if_valid=statistics.median(valid) if valid else None,
                median_threshold_if_positive_training=(
                    statistics.median(trained) if trained else None
                ),
                min_threshold_if_valid=min(valid) if valid else None,
                max_threshold_if_valid=max(valid) if valid else None,
                mean_training_seconds=statistics.mean(
                    t["training_seconds"] for t in members
                ),
                mean_training_calls=statistics.mean(
                    t["training_calls"] for t in members
                ),
                seeds=",".join(
                    str(t["seed"]) for t in sorted(members, key=lambda t: t["seed"])
                ),
                run_ids=";".join(
                    t["id"] for t in sorted(members, key=lambda t: t["seed"])
                ),
            )
        )
    if rows:
        with (ROOT / "comparisons.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(
        json.dumps(
            dict(
                trials=len(trials),
                groups=len(rows),
                positive_states=sum(t["verified"] for t in trials),
            )
        )
    )
