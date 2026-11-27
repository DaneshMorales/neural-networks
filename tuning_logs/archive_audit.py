"""Check historical Bee candidates or recorded Adam weights against final states.

Scan Bee initial/update candidates or Adam initial/post-step current weights. Test at
baseline_p + 1e-6, then raise that test p whenever a better state is found.
Candidates already below the CI margin at a LOWER p can be skipped: worsening
this fixed-state depolarizing channel cannot increase CI in the study's range.
Original trial scores/files are retained. Archive selection is reported separately.
"""

# ruff: noqa: E402
# Load frozen study sources before importing project modules.

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import torch

from models.nn_state import Model
from objectives import compute_ci, problem
from trial_worker import save_torch, threshold_witness, utc, write_json
from validate_saved import validate


def candidate_records(saved, directory):
    """Adapt the saved records without fabricating Adam's unlogged old-p scores.

    Every recorded current Adam vector is checked, plus its initial vector.
    Incumbents are copies of these vectors, so need not be checked twice.
    A winning Adam vector's CI at its recorded p is recomputed for the audit.
    """
    if saved["config"]["optimizer"]["optimizerType"] != "Adam":
        return (
            [saved["initial_state"]] if saved["initial_state"] is not None else []
        ) + saved["history"]
    initialization = directory / "initialization.json"
    initial_p = (
        json.loads(initialization.read_text())["p"]
        if initialization.exists()
        else saved["config"]["p_start"]
    )
    rows = [dict(epoch=0, p=initial_p, position=saved["initial_position"])] + saved[
        "adam_history"
    ]
    return [
        dict(
            epoch=r["epoch"],
            p=r["p"],
            evaluations=dict(
                positions=r["position"].unsqueeze(0),
                objectives=[None],
                kinds=["Adam initial" if r["epoch"] == 0 else "Adam current"],
                site_ids=[-1],
            ),
        )
        for r in rows
    ]


def audit(directory, baseline, seconds, stride, label="common"):
    started = time.perf_counter()
    saved = torch.load(directory / "history.pt", map_location="cpu", weights_only=False)
    config = saved["config"]
    model = Model(
        problem(config["n"], config["nh"], config["p_start"], config.get("m", 1))
    )
    records = candidate_records(saved, directory)
    margin = config.get("ci_margin", 1e-7)
    best_p = baseline
    best = None
    visited = filtered = evaluations = bracket_calls = 0
    nominal = sum(len(record["evaluations"]["objectives"]) for record in records)
    complete = True
    improvements = []
    last_heartbeat = 0
    for record_index, record in enumerate(records):
        if record_index % stride and record_index != len(records) - 1:
            continue
        samples = record["evaluations"]
        for index, position in enumerate(samples["positions"]):
            if time.perf_counter() - started > seconds:
                complete = False
                break
            visited += 1
            source_ci = samples["objectives"][index]
            source_ci = None if source_ci is None else float(source_ci)
            test_p = best_p + 1e-6
            if source_ci is not None and record["p"] <= test_p and source_ci < margin:
                filtered += 1
                continue
            model.setParams(position)
            model.problemConfig["p"] = test_p
            with torch.no_grad():
                ci = float(compute_ci(model))
            evaluations += 1
            if ci >= margin:
                result, calls = threshold_witness(model, position, margin)
                bracket_calls += calls
                if result is not None and result["threshold_p"] > best_p:
                    best_p = result["threshold_p"]
                    cached_source_ci = source_ci is not None
                    if source_ci is None:
                        model.problemConfig["p"] = record["p"]
                        with torch.no_grad():
                            source_ci = float(compute_ci(model))
                        evaluations += 1
                    result.update(
                        source_ci_kind=(
                            "cached" if cached_source_ci else "recomputed at recorded p"
                        ),
                        problem=problem(
                            config["n"], config["nh"], best_p, config.get("m", 1)
                        ),
                        source_trial=config["id"] + "_archive",
                        parent_trial=config["id"],
                        source_epoch=record["epoch"],
                        source_candidate_index=index,
                        source_p=record["p"],
                        source_ci=source_ci,
                        source_kind=samples["kinds"][index],
                        source_site_id=int(samples["site_ids"][index]),
                    )
                    best = result
                    save_torch(directory / f"archive_witness_{label}.pt", best)
                    improvements.append(
                        {key: value for key, value in best.items() if key != "position"}
                    )
            if time.perf_counter() - last_heartbeat > 5:
                write_json(
                    directory / f"archive_heartbeat_{label}.json",
                    dict(
                        utc=utc(),
                        visited=visited,
                        screening_calls=evaluations,
                        filtered=filtered,
                        best_p=best_p,
                        state="auditing",
                    ),
                )
                last_heartbeat = time.perf_counter()
        if not complete:
            break
    verification = None
    if best is not None:
        verification = validate(
            directory / f"archive_witness_{label}.pt",
            directory / f"archive_validation_{label}",
        )
    result = dict(
        id=config["id"],
        n=config["n"],
        m=config.get("m", 1),
        nh=config["nh"],
        seed=config["seed"],
        baseline_p=baseline,
        improvement_resolution=1e-6,
        stride=stride,
        all_candidates_scanned=complete and stride == 1,
        scan_completed=complete,
        nominal_candidates=nominal,
        visited_candidates=visited,
        filtered_below_margin_at_lower_p=filtered,
        screening_ci_calls=evaluations,
        bracketing_ci_calls=bracket_calls,
        improvements=improvements,
        archive_threshold_p=(
            None if verification is None else verification["threshold_p"]
        ),
        found_improvement=verification is not None,
        improving_witness_verified=(
            None if verification is None else verification["verified"]
        ),
        seconds=time.perf_counter() - started,
        completed_utc=utc(),
    )
    result["comparison_label"] = label
    write_json(directory / f"archive_audit_{label}.json", result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "improvements"}
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument(
        "--baseline-p",
        type=float,
        default=None,
        help="Common threshold to beat; omit to use each trial’s own reported endpoint.",
    )
    parser.add_argument("--label", default=None)
    parser.add_argument("--max-seconds-per-trial", type=float, default=180)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for directory in args.directories:
        baseline = args.baseline_p
        if baseline is None:
            baseline = json.loads((directory / "summary.json").read_text())[
                "threshold_p"
            ]
            if baseline is None:
                raise ValueError(
                    "Supply --baseline-p when the trial has no accepted endpoint."
                )
        label = args.label or ("own_endpoint" if args.baseline_p is None else "common")
        audit(directory, baseline, args.max_seconds_per_trial, args.stride, label)
