"""One recoverable tuning trial using the existing optimizer interface.

Input: a JSON config. Output: per-epoch CSV, heartbeat, resumable optimizer,
complete Torch histories, and an independently checked positive-CI witness.
Training budgets count wall time, including logging/checkpoint overhead.
"""

# ruff: noqa: E402
# Select the frozen source before importing repository modules.

import argparse
import csv
import copyreg
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

SOURCE_SNAPSHOT = Path(__file__).resolve().parent / "source_snapshot"
if SOURCE_SNAPSHOT.exists():
    sys.path.insert(0, str(SOURCE_SNAPSHOT))

import torch

from models.nn_state import Model
from optimizer import generateOptimizer, GradPolicy, NaivePolicy
from objectives import (
    compute_ci,
    flat_parameters,
    local_output,
    parameter_layout,
    problem,
)
from utils.algebra import mergeTensor


def restore_generator(device, state):
    generator = torch.Generator(device=device)
    generator.set_state(state)
    return generator


def reduce_generator(generator):
    return restore_generator, (str(generator.device), generator.get_state())


# Torch 2.0 cannot pickle Generators itself. Preserve the Bee RNG in checkpoints.
copyreg.pickle(torch.Generator, reduce_generator)


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def save_torch(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class ObservedObjective:
    """Count every call and retain best weights at every visited p, graph-free."""

    def __init__(self, margin):
        self.margin = margin
        self.calls = 0
        self.objective_seconds = 0.0
        self.stage_best = {}

    def __call__(self, model):
        start = time.perf_counter()
        value = compute_ci(model)
        self.objective_seconds += time.perf_counter() - start
        self.calls += 1
        ci = float(value.detach())
        raw_p = model.problemConfig["p"]
        p = float(raw_p.detach()) if isinstance(raw_p, torch.Tensor) else float(raw_p)
        if not math.isfinite(ci):
            raise FloatingPointError("Nonfinite objective in trial.")
        previous = self.stage_best.get(p)
        if previous is None or ci > previous["ci"]:
            self.stage_best[p] = dict(
                p=p, ci=ci, position=flat_parameters(model), call=self.calls
            )
        return value


def make_policy(config):
    if not config or config.get("type") == "none":
        return None
    kwargs = {key: value for key, value in config.items() if key != "type"}
    if config["type"] == "grad":
        return GradPolicy(**kwargs)
    if config["type"] == "naive":
        return NaivePolicy(**kwargs)
    if config["type"] == "grad_reserve":
        from experimental_policies import ReserveGradPolicy

        return ReserveGradPolicy(**kwargs)
    raise ValueError("policy.type must be grad, naive, grad_reserve, or none.")


def threshold_witness(model, position, margin, upper=0.09, tolerance=1e-6):
    """Frozen-weight bisection. A lower endpoint always has CI >= margin."""
    model.setParams(position)
    calls = 0

    def value(p, method="local"):
        nonlocal calls
        model.problemConfig["p"] = p
        calls += 1
        with torch.no_grad():
            return float(compute_ci(model, method))

    low, high = 0.0, upper
    if value(low) < margin:
        return None, calls
    censored = value(high) >= margin
    if censored:
        low = high
    else:
        while high - low > tolerance:
            mid = (low + high) / 2
            if value(mid) >= margin:
                low = mid
            else:
                high = mid
    ci = value(low)
    return (
        dict(
            threshold_p=low,
            negative_or_below_margin_p=None if censored else high,
            threshold_ci=ci,
            right_censored=censored,
            position=position.clone(),
        ),
        calls,
    )


def validate_candidates(optimizer, objective, config):
    """Check recent p stages, maximum-CI stage and retained Bee sites."""
    candidates = []
    stages = sorted(objective.stage_best.values(), key=lambda r: r["p"])
    candidates += [r["position"] for r in stages[-8:]]
    if stages:
        candidates.append(max(stages, key=lambda r: r["ci"])["position"])
    candidates.append(flat_parameters(optimizer.bestModel))
    if hasattr(optimizer, "positions"):
        candidates += list(optimizer.positions.detach().cpu())
    unique = []
    for position in candidates:
        if not any(torch.equal(position, prior) for prior in unique):
            unique.append(position)
    model = optimizer.getBestModel()
    best = None
    evaluations = 0
    for position in unique:
        result, calls = threshold_witness(
            model, position, config.get("ci_margin", 1e-7)
        )
        evaluations += calls
        if result is not None and (
            best is None or result["threshold_p"] > best["threshold_p"]
        ):
            best = result
    if best is not None:
        model.setParams(best["position"])
        model.problemConfig["p"] = best["threshold_p"]
        with torch.no_grad():
            best["independent_ci"] = float(compute_ci(model, "local_kraus"))
            evaluations += 1
            if config["n"] <= 5:
                best["joint_ci"] = float(compute_ci(model, "joint"))
                evaluations += 1
            psi = model.getState()
            rho = mergeTensor(local_output(psi, best["threshold_p"], config["n"]))
            best.update(
                state_norm=float(torch.linalg.vector_norm(psi)),
                trace_real=float(rho.trace().real),
                trace_imag=float(rho.trace().imag),
                hermitian_error=float((rho - rho.conj().T).abs().max()),
                min_eigenvalue=float(
                    torch.linalg.eigvalsh((rho + rho.conj().T) / 2).min()
                ),
            )
        best["verified"] = (
            best["independent_ci"] >= config.get("ci_margin", 1e-7) - 1e-10
            and abs(best["threshold_ci"] - best["independent_ci"]) < 1e-9
            and abs(best["state_norm"] - 1) < 1e-10
            and abs(best["trace_real"] - 1) < 1e-10
            and best["hermitian_error"] < 1e-10
            and best["min_eigenvalue"] > -1e-10
        )
    return best, evaluations, len(unique)


def run(config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    torch.set_num_threads(config.get("threads", 1))
    torch.set_num_interop_threads(1)
    torch.manual_seed(config["seed"])
    start = time.perf_counter()
    resume = directory / "resume.pt"
    restored = False
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        optimizer = state["optimizer"]
        objective = optimizer.objective
        prior_seconds = state["active_seconds"]
        torch.set_rng_state(state["torch_rng"])
        restored = True
    else:
        model = Model(
            problem(config["n"], config["nh"], config["p_start"], config.get("m", 1))
        )
        if config.get("initial_checkpoint") and config.get("embed_checkpoint"):
            raise ValueError("Choose initial_checkpoint or embed_checkpoint, not both.")
        initialization_info = dict(kind="cold")
        checkpoint_path = config.get("initial_checkpoint") or config.get(
            "embed_checkpoint"
        )
        if checkpoint_path:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            if config.get("embed_checkpoint"):
                from initialization import embed_rbm

                initialization_info = dict(
                    kind="embedded", **embed_rbm(model, checkpoint)
                )
            else:
                model.setParams(checkpoint["position"])
                initialization_info = dict(kind="checkpoint")
            initialization_info["source"] = str(checkpoint_path)
            if config.get("use_checkpoint_p", True):
                model.problemConfig["p"] = checkpoint["threshold_p"]
        jitter = config.get("initial_jitter", 0.0)
        if (
            isinstance(jitter, bool)
            or not isinstance(jitter, (int, float))
            or not math.isfinite(jitter)
            or jitter < 0
        ):
            raise ValueError(
                "initial_jitter must be a finite nonnegative standard deviation."
            )
        if jitter:
            with torch.no_grad():
                for parameter in model.getParams():
                    parameter.add_(torch.randn_like(parameter) * jitter)
        initialization_info["jitter_std"] = jitter
        initialization_info["p"] = float(model.problemConfig["p"])
        write_json(directory / "initialization.json", initialization_info)
        objective = ObservedObjective(config.get("ci_margin", 1e-7))
        policy = (
            None
            if config.get("warmup_epochs", 0) > 0
            else make_policy(config.get("policy"))
        )
        optimizer = generateOptimizer(
            model, config["optimizer"], objective=objective, continuationPolicy=policy
        )
        optimizer.tuningInitialPosition = flat_parameters(model)
        optimizer.tuningInitialization = initialization_info
        prior_seconds = 0.0

    def elapsed():
        return prior_seconds + time.perf_counter() - start

    checkpoint_seconds = 0.0

    def checkpoint():
        nonlocal checkpoint_seconds
        before = time.perf_counter()
        save_torch(
            resume,
            dict(
                optimizer=optimizer,
                active_seconds=elapsed(),
                torch_rng=torch.get_rng_state(),
            ),
        )
        checkpoint_seconds += time.perf_counter() - before

    progress_path = directory / "progress.csv"
    if restored and progress_path.exists():
        old_rows = list(csv.DictReader(progress_path.open()))
        kept = [r for r in old_rows if int(r["epoch"]) <= optimizer.epoch]
        discarded = [r for r in old_rows if int(r["epoch"]) > optimizer.epoch]
        if discarded:
            with (directory / "discarded_progress.csv").open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(discarded[0]))
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(discarded)
            with progress_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(old_rows[0]))
                w.writeheader()
                w.writerows(kept)
    fields = [
        "epoch",
        "active_seconds",
        "p",
        "best_ci",
        "current_ci",
        "pre_p_ci",
        "dci_dp",
        "growth_window",
        "average_wait",
        "p_steps",
        "calls",
        "site_ci_mean",
        "site_ci_std",
        "parameter_site_rms",
        "mean_radius",
        "scout_best_ci",
        "forager_best_ci",
        "restart_count",
    ]
    progress = progress_path.open("a", newline="")
    writer = csv.DictWriter(progress, fieldnames=fields)
    if progress_path.stat().st_size == 0:
        writer.writeheader()
    last_checkpoint = time.perf_counter()
    last_heartbeat = 0
    stop = "epoch_budget"
    absolute_deadline = datetime.fromisoformat(
        config["training_deadline_utc"]
    ).timestamp()
    try:
        while optimizer.epoch < config.get("max_epochs", 3000):
            if time.time() >= absolute_deadline:
                stop = "session_deadline"
                break
            if elapsed() >= config["max_seconds"]:
                stop = "time_budget"
                break
            if objective.calls >= config.get("max_calls", 10**9):
                stop = "call_budget"
                break
            if (
                optimizer.continuationPolicy is None
                and config.get("policy")
                and optimizer.epoch >= config.get("warmup_epochs", 0)
            ):
                optimizer.continuationPolicy = make_policy(config["policy"])
            optimizer.step()
            if config["optimizer"]["optimizerType"] == "Adam":
                if not hasattr(optimizer, "tuningAdamHistory"):
                    optimizer.tuningAdamHistory = []
                optimizer.tuningAdamHistory.append(
                    dict(
                        epoch=optimizer.epoch,
                        p=optimizer.history[-1]["p"],
                        gradients=torch.cat(
                            [
                                g.detach().reshape(-1).cpu()
                                for g in optimizer.lastGradients
                            ]
                        ).clone(),
                        position=flat_parameters(optimizer.model),
                        best_position=flat_parameters(optimizer.bestModel),
                        best_p=float(optimizer.currentP),
                        best_ci=optimizer.bestValue,
                    )
                )
            policy = optimizer.continuationPolicy
            latest = (
                optimizer.continuationHistory[-1]
                if optimizer.continuationHistory
                else None
            )
            windows = getattr(policy, "windowHistory", [])
            last_window = windows[-1] if windows else {}
            row = dict(
                epoch=optimizer.epoch,
                active_seconds=elapsed(),
                p=float(optimizer.currentP),
                best_ci=optimizer.bestValue,
                current_ci=optimizer.currentValue,
                pre_p_ci=last_window.get("ci"),
                dci_dp=None if latest is None else latest.dci_dp,
                growth_window=getattr(policy, "current_growth_threshold", None),
                average_wait=getattr(policy, "average_wait", None),
                p_steps=len(optimizer.pHistory),
                calls=objective.calls,
            )
            if hasattr(optimizer, "positions"):
                record = optimizer.history[-1]
                scores = record["site_objectives"]
                positions = record["positions"].double()
                samples = record["evaluations"]
                kinds = samples["kinds"]
                row.update(
                    site_ci_mean=float(scores.mean()),
                    site_ci_std=float(scores.std(unbiased=False)),
                    parameter_site_rms=float(
                        positions.var(dim=0, unbiased=False).mean().sqrt()
                    ),
                    mean_radius=float(record["neighborhood_radii"].mean()),
                    restart_count=len(record["restarted_site_ids"]),
                )
                for kind in ("scout", "forager"):
                    values = [
                        float(v)
                        for v, k in zip(samples["objectives"], kinds)
                        if k == kind
                    ]
                    row[kind + "_best_ci"] = max(values) if values else None
            writer.writerow(row)
            now = time.perf_counter()
            if now - last_heartbeat >= 5:
                progress.flush()
                write_json(
                    directory / "heartbeat.json",
                    dict(
                        utc=utc(),
                        pid=os.getpid(),
                        epoch=optimizer.epoch,
                        calls=objective.calls,
                        p=float(optimizer.currentP),
                        ci=optimizer.bestValue,
                        active_seconds=elapsed(),
                        state="training",
                        restored=restored,
                    ),
                )
                last_heartbeat = now
            if now - last_checkpoint >= config.get("checkpoint_every_seconds", 30):
                checkpoint()
                last_checkpoint = time.perf_counter()
        progress.flush()
        checkpoint()
        training_seconds = elapsed()
        write_json(
            directory / "heartbeat.json",
            dict(
                utc=utc(),
                pid=os.getpid(),
                state="validating",
                epoch=optimizer.epoch,
                calls=objective.calls,
                active_seconds=elapsed(),
            ),
        )
        best, validation_calls, checked = validate_candidates(
            optimizer, objective, config
        )
        summary = dict(
            id=config["id"],
            experiment=config["experiment"],
            n=config["n"],
            m=config.get("m", 1),
            nh=config["nh"],
            seed=config["seed"],
            p_start=config["p_start"],
            optimizer_type=config["optimizer"]["optimizerType"],
            epochs=optimizer.epoch,
            training_seconds=training_seconds,
            total_seconds=elapsed(),
            stop_reason=stop,
            training_calls=objective.calls,
            validation_calls=validation_calls,
            objective_seconds=objective.objective_seconds,
            checkpoint_seconds=checkpoint_seconds,
            restored=restored,
            final_p=float(optimizer.currentP),
            final_ci=optimizer.bestValue,
            p_steps=len(optimizer.pHistory),
            decays=len(getattr(optimizer.continuationPolicy, "decayHistory", [])),
            max_training_ci=max(
                (r["ci"] for r in objective.stage_best.values()), default=None
            ),
            checked_candidates=checked,
            threshold_p=None if best is None else best["threshold_p"],
            threshold_ci=None if best is None else best["threshold_ci"],
            verified=False if best is None else best["verified"],
            right_censored=False if best is None else best["right_censored"],
            completed_utc=utc(),
        )
        policy_config = config.get("policy") or {}
        bee_config = config["optimizer"]
        summary.update(
            variant=config.get("variant", "baseline"),
            warmup_epochs=config.get("warmup_epochs", 0),
            growth_threshold=policy_config.get("growth_threshold"),
            target_ci=policy_config.get("target_ci"),
            max_p_step=policy_config.get("max_step"),
            dynamic_window_decay=policy_config.get("dynamic_window_decay"),
            window_decay=policy_config.get("window_decay"),
            n_sites=bee_config.get("n_sites"),
            n_scouts=bee_config.get("n_scouts"),
            initial_ngh=bee_config.get("initial_ngh"),
            bounds=bee_config.get("max_param_value"),
            lr=bee_config.get("lr"),
            initial_checkpoint=config.get("initial_checkpoint"),
            embed_checkpoint=config.get("embed_checkpoint"),
            initial_jitter=config.get("initial_jitter", 0.0),
            initialization_kind=getattr(optimizer, "tuningInitialization", {}).get(
                "kind", "unspecified"
            ),
        )
        if best is not None:
            best.update(
                problem=problem(
                    config["n"], config["nh"], best["threshold_p"], config.get("m", 1)
                ),
                source_trial=config["id"],
            )
            save_torch(directory / "witness.pt", best)
            write_json(
                directory / "witness.json",
                {k: v for k, v in best.items() if k != "position"},
            )
        save_torch(
            directory / "history.pt",
            dict(
                config=config,
                history=optimizer.history,
                initial_state=getattr(optimizer, "initialState", None),
                initial_position=getattr(optimizer, "tuningInitialPosition", None),
                initialization_info=getattr(optimizer, "tuningInitialization", None),
                refresh_history=getattr(optimizer, "refreshHistory", []),
                p_history=optimizer.pHistory,
                continuation_history=[asdict(r) for r in optimizer.continuationHistory],
                window_history=getattr(
                    optimizer.continuationPolicy, "windowHistory", []
                ),
                decay_history=getattr(optimizer.continuationPolicy, "decayHistory", []),
                adam_history=getattr(optimizer, "tuningAdamHistory", []),
                stage_best=objective.stage_best,
                parameter_info=getattr(optimizer, "parameterInfo", None)
                or parameter_layout(optimizer.model),
                best_position=flat_parameters(optimizer.bestModel),
            ),
        )
        summary["total_seconds"] = elapsed()
        summary["history_bytes"] = (directory / "history.pt").stat().st_size
        write_json(directory / "summary.json", summary)
        write_json(
            directory / "heartbeat.json",
            dict(
                utc=utc(),
                pid=os.getpid(),
                state="complete",
                epoch=optimizer.epoch,
                calls=objective.calls,
                active_seconds=elapsed(),
            ),
        )
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        progress.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    write_json(
        args.directory / "heartbeat.json",
        dict(utc=utc(), pid=os.getpid(), state="starting"),
    )
    try:
        run(json.loads(args.config.read_text()), args.directory)
    except Exception:
        args.directory.mkdir(parents=True, exist_ok=True)
        (args.directory / "error.txt").write_text(traceback.format_exc())
        write_json(
            args.directory / "failure.json",
            dict(utc=utc(), error=traceback.format_exc()),
        )
        raise
