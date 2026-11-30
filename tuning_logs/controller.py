"""Supervise a queue of recoverable trials until the fixed training deadline.

Two workers by default, each with one Torch thread. Check health every five
seconds; record hourly checks; retry a failed trial once. Only child processes
started here are managed. Create stop_after_current.flag to finish active trials
and exit without launching more. queue.json may be updated atomically at any time.
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import psutil

from trial_worker import utc, write_json

ROOT = Path(__file__).resolve().parent


def event(kind, **values):
    with (ROOT / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(utc=utc(), event=kind, **values)) + "\n")


def append_csv(path, row):
    has_header = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not has_header:
            writer.writeheader()
        writer.writerow(row)


def collect_runs():
    rows = [
        json.loads(path.read_text())
        for path in (ROOT / "trials").glob("*/summary.json")
    ]
    rows.sort(key=lambda row: row["completed_utc"])
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        temporary = ROOT / f"runs.csv.tmp.{os.getpid()}"
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(ROOT / "runs.csv")
    return rows


@dataclass
class Worker:
    config: dict
    process: subprocess.Popen
    log: object
    attempt: int
    started: float

    @property
    def directory(self):
        return ROOT / "trials" / self.config["id"]

    def health(self):
        heartbeat_path = self.directory / "heartbeat.json"
        heartbeat = (
            json.loads(heartbeat_path.read_text()) if heartbeat_path.exists() else {}
        )
        age = time.time() - heartbeat_path.stat().st_mtime if heartbeat else None
        checkpoint = self.directory / "resume.pt"
        try:
            rss = psutil.Process(self.process.pid).memory_info().rss
        except psutil.Error:
            rss = None
        return dict(
            id=self.config["id"],
            pid=self.process.pid,
            state=heartbeat.get("state", "starting"),
            heartbeat_age_seconds=age,
            rss_bytes=rss,
            epoch=heartbeat.get("epoch"),
            p=heartbeat.get("p"),
            ci=heartbeat.get("ci"),
            checkpoint_age_seconds=(
                time.time() - checkpoint.stat().st_mtime
                if checkpoint.exists()
                else None
            ),
        )

    def termination_reason(self, health, deadline):
        if time.time() > deadline + 600:
            return "finalization_deadline"
        if (
            health["rss_bytes"]
            and health["rss_bytes"] > self.config.get("max_memory_gib", 2) * 2**30
        ):
            return "worker_memory_limit"
        if time.time() - self.started <= 30:
            return None
        patience = self.config.get("stall_seconds", 180)
        if health["state"] == "validating":
            patience = self.config.get("validation_timeout_seconds", 600)
        age = health["heartbeat_age_seconds"]
        if age is None and time.time() - self.started > patience:
            return "missing_heartbeat"
        if age is not None and age > patience:
            return "stale_heartbeat"
        return None

    def terminate(self, reason):
        event("worker_terminated", id=self.config["id"], cause=reason)
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def launch(config, attempt):
    directory = ROOT / "trials" / config["id"]
    directory.mkdir(parents=True, exist_ok=True)
    input_path = directory / "input.json"
    write_json(input_path, config)
    log = (directory / f"worker_attempt_{attempt}.log").open("a")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(ROOT / "source_snapshot") + os.pathsep + environment.get("PYTHONPATH", "")
    )
    process = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "trial_worker.py"),
            str(input_path),
            "--directory",
            str(directory),
        ],
        stdout=log,
        stderr=log,
        cwd=ROOT,
        env=environment,
    )
    event("trial_started", id=config["id"], pid=process.pid, attempt=attempt)
    return Worker(config, process, log, attempt, time.time())


def main(max_workers):
    session = json.loads((ROOT / "session.json").read_text())
    started = datetime.fromisoformat(session["started_utc"]).timestamp()
    deadline = datetime.fromisoformat(session["max_training_deadline_utc"]).timestamp()
    (ROOT / "trials").mkdir(exist_ok=True)
    completed = {row["id"] for row in collect_runs()}
    failed_path = ROOT / "failed_trials.json"
    failures = (
        set(json.loads(failed_path.read_text())) if failed_path.exists() else set()
    )
    previous_events = []
    for line in (
        (ROOT / "events.jsonl").read_text().splitlines()
        if (ROOT / "events.jsonl").exists()
        else []
    ):
        try:
            previous_events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    recoveries = sum(row["event"] == "retry" for row in previous_events)
    checks = list(csv.DictReader((ROOT / "hourly_checkins.csv").open()))
    next_hour = max([0] + [int(row["hour"]) for row in checks]) + 1
    workers = []
    event(
        "controller_started",
        pid=os.getpid(),
        workers=max_workers,
        completed=len(completed),
    )
    while time.time() < deadline or workers:
        for worker in list(workers):
            health = worker.health()
            reason = worker.termination_reason(health, deadline)
            if reason and worker.process.poll() is None:
                worker.terminate(reason)
            code = worker.process.poll()
            if code is None:
                continue
            worker.log.close()
            workers.remove(worker)
            succeeded = code == 0 and (worker.directory / "summary.json").exists()
            if succeeded:
                completed.add(worker.config["id"])
                collect_runs()
                event("trial_completed", id=worker.config["id"], attempt=worker.attempt)
                print(
                    json.dumps(
                        dict(
                            event="completed",
                            id=worker.config["id"],
                            total=len(completed),
                        )
                    ),
                    flush=True,
                )
            elif worker.attempt < 2 and time.time() < deadline:
                event(
                    "retry",
                    id=worker.config["id"],
                    returncode=code,
                    resume=(worker.directory / "resume.pt").exists(),
                )
                recoveries += 1
                workers.append(launch(worker.config, worker.attempt + 1))
            else:
                failures.add(worker.config["id"])
                write_json(failed_path, sorted(failures))
                event(
                    "trial_failed",
                    id=worker.config["id"],
                    returncode=code,
                    attempt=worker.attempt,
                )
        stop_requested = (ROOT / "stop_after_current.flag").exists()
        try:
            queue = json.loads((ROOT / "queue.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            queue = []
        occupied = {worker.config["id"] for worker in workers}
        pending = [
            config
            for config in queue
            if config["id"] not in completed | failures | occupied
            and not config.get("disabled", False)
        ]
        while (
            pending
            and len(workers) < max_workers
            and time.time() < deadline
            and not stop_requested
            and psutil.virtual_memory().available > 1.5 * 2**30
        ):
            workers.append(launch(pending.pop(0), 1))
        health = [worker.health() for worker in workers]
        remaining = max(0, (deadline - time.time()) / 60)
        write_json(
            ROOT / "heartbeat.json",
            dict(
                utc=utc(),
                controller_pid=os.getpid(),
                state="training" if workers else "waiting_for_queue",
                max_workers=max_workers,
                active_trials=health,
                completed_trials=len(completed),
                failed_trials=len(failures),
                recoveries=recoveries,
                remaining_training_minutes=remaining,
            ),
        )
        if time.time() >= started + next_hour * 3600:
            ages = [
                row["heartbeat_age_seconds"]
                for row in health
                if row["heartbeat_age_seconds"] is not None
            ]
            append_csv(
                ROOT / "hourly_checkins.csv",
                dict(
                    hour=next_hour,
                    checked_utc=utc(),
                    checked_toronto=datetime.now(
                        ZoneInfo("America/Toronto")
                    ).isoformat(),
                    controller_alive=True,
                    heartbeat_age_s=max(ages) if ages else None,
                    completed_trials=len(completed),
                    failed_trials=len(failures),
                    recoveries=recoveries,
                    remaining_minutes=remaining,
                    notes="Active: " + ", ".join(row["id"] for row in health),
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
        if stop_requested and not workers:
            break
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    main(args.workers)
