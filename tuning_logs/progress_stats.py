"""Summarize scalar logs without loading tensors. Near-threshold means p>=0.06.

Positive means CI>=the configured margin. Scout/forager fractions count epochs
with AT LEAST ONE positive trial of that kind, not the fraction of individual bees.
"""

import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def average(values):
    return statistics.mean(values) if values else None


def analyze(directory):
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    data = list(csv.DictReader((directory / "progress.csv").open()))
    policy = config.get("policy") or {}
    margin = config.get("ci_margin", 1e-7)
    target = policy.get("target_ci")
    initialization = directory / "initialization.json"
    initial_p = (
        json.loads(initialization.read_text())["p"]
        if initialization.exists()
        else config["p_start"]
    )
    previous_time, previous_p = 0.0, initial_p
    weighted_pre, weighted_post, duration = 0.0, 0.0, 0.0
    near, accepted, increments = [], [], []
    scout_samples, forager_samples = [], []
    first_positive = None
    for row in data:
        seconds, p, post = (
            number(row, key) for key in ("active_seconds", "p", "best_ci")
        )
        pre = number(row, "pre_p_ci")
        if pre is None:
            pre = post
        elapsed = max(0, seconds - previous_time)
        weighted_pre += pre * elapsed
        weighted_post += post * elapsed
        duration += elapsed
        if previous_p >= 0.06:
            near.append(pre)
        if pre >= margin:
            accepted.append(previous_p)
        if post >= margin:
            accepted.append(p)
            if first_positive is None:
                first_positive = int(row["epoch"])
        if p > previous_p:
            increments.append(p - previous_p)
        scout = number(row, "scout_best_ci")
        forager = number(row, "forager_best_ci")
        if scout is not None:
            scout_samples.append(scout)
        if forager is not None:
            forager_samples.append(forager)
        previous_time, previous_p = seconds, p
    cap = policy.get("max_step")
    sites = config["optimizer"].get("n_sites")
    restarts = sum(number(row, "restart_count") or 0 for row in data)
    result = dict(
        id=config["id"],
        experiment=config["experiment"],
        variant=config.get("variant", "baseline"),
        n=config["n"],
        m=config.get("m", 1),
        nh=config["nh"],
        seed=config["seed"],
        p_start=config["p_start"],
        target_ci=target,
        mean_pre_continuation_ci=weighted_pre / duration,
        mean_post_continuation_ci=weighted_post / duration,
        mean_pre_ci_at_p_ge_006=average(near),
        max_ci_seen=summary["max_training_ci"],
        max_p_with_accepted_ci=max(accepted) if accepted else None,
        first_positive_epoch=first_positive,
        capped_step_fraction=(
            None
            if not cap or not increments
            else sum(step >= cap * (1 - 1e-7) for step in increments) / len(increments)
        ),
        fraction_epochs_any_positive_scout=(
            None
            if not scout_samples
            else sum(ci >= margin for ci in scout_samples) / len(scout_samples)
        ),
        fraction_epochs_any_positive_forager=(
            None
            if not forager_samples
            else sum(ci >= margin for ci in forager_samples) / len(forager_samples)
        ),
        restart_fraction_of_site_searches=(
            None if not sites else restarts / (sites * len(data))
        ),
        final_parameter_site_rms=number(data[-1], "parameter_site_rms"),
        final_mean_radius=number(data[-1], "mean_radius"),
    )
    (directory / "progress_statistics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    rows = [
        analyze(path.parent)
        for path in sorted((ROOT / "trials").glob("*/summary.json"))
    ]
    if rows:
        with (ROOT / "progress_statistics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(analyzed_trials=len(rows))))
