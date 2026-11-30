"""Supervise the editable trial queue until the fixed training deadline.

Checks worker heartbeat/RSS every five seconds, resumes once after a failure,
and records an hourly health check. Only processes launched here are managed.
Append new trial dictionaries to queue.json while this controller is running.
"""

import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import psutil

from trial_worker import write_json, utc

ROOT = Path(__file__).resolve().parent


def append_csv(path, row):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def collect_runs():
    rows = []
    for path in sorted((ROOT / "trials").glob("*/summary.json")):
        rows.append(json.loads(path.read_text()))
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        temporary = ROOT / "runs.csv.tmp"
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(ROOT / "runs.csv")
    return rows


def event(kind, **values):
    with (ROOT / "events.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=utc(), event=kind, **values)) + "\n")


def main():
    session = json.loads((ROOT / "session.json").read_text())
    started = datetime.fromisoformat(session["started_utc"]).timestamp()
    deadline = datetime.fromisoformat(session["max_training_deadline_utc"]).timestamp()
    completed = {r["id"] for r in collect_runs()}
    failures = (
        set(json.loads((ROOT / "failed_trials.json").read_text()))
        if (ROOT / "failed_trials.json").exists()
        else set()
    )
    recoveries = 0
    active = None
    worker = None
    log = None
    active_attempt = 0
    worker_started = 0
    next_hour = int((time.time() - started) // 3600) + 1
    previous_checks = list(csv.DictReader((ROOT / "hourly_checkins.csv").open()))
    if previous_checks:
        next_hour = max(next_hour, max(int(r["hour"]) for r in previous_checks) + 1)
    (ROOT / "trials").mkdir(exist_ok=True)
    event("controller_started", pid=os.getpid(), completed=len(completed))
    while time.time() < deadline or worker is not None:
        now = time.time()
        heartbeat_age = None
        peak = None
        if worker is not None:
            path = ROOT / "trials" / active["id"] / "heartbeat.json"
            if path.exists():
                heartbeat_age = now - path.stat().st_mtime
            try:
                peak = psutil.Process(worker.pid).memory_info().rss
            except psutil.Error:
                pass
            cause = None
            if now >= deadline + 60:
                cause = "training_deadline"
            elif peak and peak > active.get("max_memory_gib", 2) * 2**30:
                cause = "worker_memory_limit"
            elif (
                now - worker_started > 30
                and heartbeat_age is not None
                and heartbeat_age > active.get("stall_seconds", 180)
            ):
                cause = "stale_heartbeat"
            elif heartbeat_age is None and now - worker_started > active.get(
                "stall_seconds", 180
            ):
                cause = "missing_heartbeat"
            if cause and worker.poll() is None:
                event(
                    "worker_terminated",
                    id=active["id"],
                    cause=cause,
                    heartbeat_age=heartbeat_age,
                    rss=peak,
                )
                worker.terminate()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
            code = worker.poll()
            if code is not None:
                log.close()
                log = None
                directory = ROOT / "trials" / active["id"]
                good = code == 0 and (directory / "summary.json").exists()
                if good:
                    completed.add(active["id"])
                    collect_runs()
                    event("trial_completed", id=active["id"], attempt=active_attempt)
                    active = None
                    worker = None
                elif active_attempt < 2 and now < deadline:
                    event(
                        "retry",
                        id=active["id"],
                        returncode=code,
                        resume=(directory / "resume.pt").exists(),
                    )
                    recoveries += 1
                    worker = None
                else:
                    failures.add(active["id"])
                    write_json(ROOT / "failed_trials.json", sorted(failures))
                    event(
                        "trial_failed",
                        id=active["id"],
                        returncode=code,
                        attempt=active_attempt,
                    )
                    active = None
                    worker = None
        if worker is None and now < deadline:
            if active is None:
                queue = (
                    json.loads((ROOT / "queue.json").read_text())
                    if (ROOT / "queue.json").exists()
                    else []
                )
                active = next(
                    (
                        c
                        for c in queue
                        if c["id"] not in completed | failures
                        and not c.get("disabled", False)
                    ),
                    None,
                )
                active_attempt = 0
            if active is not None:
                directory = ROOT / "trials" / active["id"]
                directory.mkdir(exist_ok=True)
                config_path = directory / "input.json"
                write_json(config_path, active)
                active_attempt += 1
                log = (directory / f"worker_attempt_{active_attempt}.log").open("a")
                environment = os.environ.copy()
                environment["PYTHONPATH"] = (
                    str(ROOT / "source_snapshot")
                    + os.pathsep
                    + environment.get("PYTHONPATH", "")
                )
                worker = subprocess.Popen(
                    [
                        sys.executable,
                        str(ROOT / "trial_worker.py"),
                        str(config_path),
                        "--directory",
                        str(directory),
                    ],
                    stdout=log,
                    stderr=log,
                    cwd=ROOT,
                    env=environment,
                )
                worker_started = time.time()
                event(
                    "trial_started",
                    id=active["id"],
                    pid=worker.pid,
                    attempt=active_attempt,
                )
        write_json(
            ROOT / "heartbeat.json",
            dict(
                utc=utc(),
                controller_pid=os.getpid(),
                state="training" if worker else "waiting_for_queue",
                active_trial=None if active is None else active["id"],
                worker_pid=None if worker is None else worker.pid,
                worker_heartbeat_age_seconds=heartbeat_age,
                worker_rss_bytes=peak,
                completed_trials=len(completed),
                failed_trials=len(failures),
                recoveries=recoveries,
                remaining_training_minutes=max(0, (deadline - now) / 60),
            ),
        )
        if now >= started + next_hour * 3600:
            local = datetime.now(ZoneInfo("America/Toronto")).isoformat()
            append_csv(
                ROOT / "hourly_checkins.csv",
                dict(
                    hour=next_hour,
                    checked_utc=utc(),
                    checked_toronto=local,
                    controller_alive=True,
                    heartbeat_age_s=heartbeat_age,
                    completed_trials=len(completed),
                    failed_trials=len(failures),
                    recoveries=recoveries,
                    remaining_minutes=max(0, (deadline - now) / 60),
                    notes=(
                        "Worker checked; checkpoint/retry supervision active."
                        if worker
                        else "Queue exhausted; awaiting next planned comparison."
                    ),
                ),
            )
            event(
                "hourly_health_check",
                hour=next_hour,
                completed=len(completed),
                failures=len(failures),
                recoveries=recoveries,
            )
            next_hour += 1
        time.sleep(5)
    event(
        "controller_finished",
        completed=len(completed),
        failures=len(failures),
        recoveries=recoveries,
    )
    write_json(
        ROOT / "heartbeat.json",
        dict(
            utc=utc(),
            controller_pid=os.getpid(),
            state="finished",
            completed_trials=len(completed),
            failed_trials=len(failures),
            recoveries=recoveries,
        ),
    )


if __name__ == "__main__":
    main()
