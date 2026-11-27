"""Check saved study files without loading large Torch histories.

Run after a batch or before handing the study over. This checks file integrity
and accounting, not the CI calculation; validate_saved.py performs that check.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    errors = []
    manifest = json.loads((ROOT / "source_manifest.json").read_text())
    for entry in manifest["files"]:
        for base in [ROOT / "source_snapshot", ROOT.parent]:
            path = base / entry["path"]
            if not path.exists() or digest(path) != entry["sha256"]:
                errors.append(f"Source differs from recorded snapshot: {path}")

    summaries = [
        json.loads(path.read_text())
        for path in (ROOT / "trials").glob("*/summary.json")
    ]
    for summary in summaries:
        directory = ROOT / "trials" / summary["id"]
        required = ["config.json", "progress.csv", "history.pt", "resume.pt"]
        if summary["verified"]:
            required += ["witness.pt", "witness.json"]
        for name in required:
            if not (directory / name).is_file():
                errors.append(f"Missing trial file: {directory / name}")

    exported = 0
    for directory in sorted((ROOT / "checkpoints").glob("m*_n*")):
        source = json.loads((directory / "source.json").read_text())
        check = json.loads((directory / "witness.json").read_text())
        if not check["verified"] or not check["gradient_verified"]:
            errors.append(f"Export lacks passed checks: {directory}")
        copies = {
            "witness.pt": "witness",
            "witness.json": "verification",
            "training_config.json": "configuration",
        }
        for name, field in copies.items():
            original = Path(source[field])
            if not original.is_file() or digest(directory / name) != digest(original):
                errors.append(f"Export differs from its source: {directory / name}")
        exported += 1

    queue = json.loads((ROOT / "queue.json").read_text())
    completed = {row["id"] for row in summaries}
    enabled = [row for row in queue if not row.get("disabled", False)]
    failures = (
        json.loads((ROOT / "failed_trials.json").read_text())
        if (ROOT / "failed_trials.json").exists()
        else []
    )
    health = json.loads((ROOT / "heartbeat.json").read_text())
    report = dict(
        checked_utc=datetime.now(timezone.utc).isoformat(),
        completed_trials=len(summaries),
        transfer_only_trials=sum(
            row.get("optimizer_type") == "Adam" and row.get("lr") == 0
            for row in summaries
        ),
        optimization_trials=sum(
            not (row.get("optimizer_type") == "Adam" and row.get("lr") == 0)
            for row in summaries
        ),
        enabled_planned_trials=len(enabled),
        unfinished_enabled_ids=[
            row["id"] for row in enabled if row["id"] not in completed
        ],
        disabled_planned_ids=[row["id"] for row in queue if row.get("disabled", False)],
        failed_trial_ids=failures,
        controller_state=health["state"],
        active_trials=[row["id"] for row in health.get("active_trials", [])],
        trial_training_worker_hours=sum(row["training_seconds"] for row in summaries)
        / 3600,
        trial_process_hours_excluding_startup=sum(
            row["total_seconds"] for row in summaries
        )
        / 3600,
        training_calls=sum(row["training_calls"] for row in summaries),
        validation_calls_in_trials=sum(row["validation_calls"] for row in summaries),
        complete_history_gib=sum(
            (ROOT / "trials" / row["id"] / "history.pt").stat().st_size
            for row in summaries
            if (ROOT / "trials" / row["id"] / "history.pt").exists()
        )
        / 2**30,
        frozen_source_files_checked=len(manifest["files"]),
        exported_problem_settings_checked=exported,
        errors=errors,
        passed=not errors,
    )
    path = ROOT / "resources/artifact_audit.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
