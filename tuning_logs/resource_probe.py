"""Reproducible CI timing and memory probes, each in a fresh child process.

Example: python resource_probe.py --output resources
No training or model files are changed. Unsafe analytic memory estimates are
recorded as skipped; a child also has a wall-time limit. Units are explicit.
"""

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


def estimate(n, m, nh=12):
    matrix = 2 ** (m + n)
    density = 16 * matrix**2
    joint = 16 * 16**n
    return dict(
        n=n,
        m=m,
        nv=m + n,
        nh=nh,
        parameters=2 * (nh * (m + n) + m + n + nh),
        state_dimension=matrix,
        density_bytes=density,
        joint_kraus_bytes=joint,
        local_grad_estimate_bytes=350 * 2**20 + 10 * n * density,
        joint_grad_estimate_bytes=350 * 2**20 + 4 * joint + 10 * density,
    )


def child(args):
    import psutil
    import torch
    from models.nn_state import Model
    from objectives import compute_ci, problem

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(818)
    model = Model(problem(args.n, 12, 0.06, args.m))
    for parameter in model.getParams():
        parameter.requires_grad_(True)
    row = dict(estimate(args.n, args.m), method=args.method, threads=args.threads)
    row["rss_start_bytes"] = psutil.Process().memory_info().rss
    for mode in ("value", "weights_grad", "p_grad"):
        times = []
        for repeat in range(4):
            start = time.perf_counter()
            if mode == "value":
                with torch.no_grad():
                    value = compute_ci(model, args.method)
            elif mode == "weights_grad":
                value = compute_ci(model, args.method)
                torch.autograd.grad(value, model.getParams())
            else:
                p = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
                model.problemConfig["p"] = p
                value = compute_ci(model, args.method)
                torch.autograd.grad(value, p)
                model.problemConfig["p"] = 0.06
            times.append(time.perf_counter() - start)
            if sum(times) > 2:
                break
        values = sorted(times[1:] or times)
        row[mode + "_seconds"] = values[len(values) // 2]
        row[mode + "_samples"] = len(times)
        del value
    row["rss_end_bytes"] = psutil.Process().memory_info().rss
    row["status"] = "ok"
    print(json.dumps(row), flush=True)


def hardware():
    import psutil
    import torch
    import qucumber

    return dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        platform=platform.platform(),
        machine=platform.machine(),
        python=sys.version,
        python_executable=sys.executable,
        torch=torch.__version__,
        qucumber=getattr(qucumber, "__version__", "unknown"),
        cpu_logical=psutil.cpu_count(),
        cpu_physical=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total,
        available_ram_bytes=psutil.virtual_memory().available,
        default_torch_threads=torch.get_num_threads(),
        cuda=torch.cuda.is_available(),
        mps=bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ),
    )


def main(args):
    import psutil

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "hardware.json").write_text(json.dumps(hardware(), indent=2))
    cap = min(args.max_memory_gib * 2**30, psutil.virtual_memory().available * 0.45)
    tasks = [(n, 1, "local", 1) for n in range(1, args.max_n + 1)]
    tasks += [(n, 1, "joint", 1) for n in range(1, min(args.max_n, 6) + 1)]
    tasks += [(n, 2, "local", 1) for n in (4, 6, 8) if n <= args.max_n]
    tasks += [
        (n, 1, "local", threads)
        for n in (4, 7, 8)
        if n <= args.max_n
        for threads in (2, 4, 8)
    ]
    previous = []
    if args.retry_failed and (args.output / "resource_measurements.csv").exists():
        previous = list(
            csv.DictReader((args.output / "resource_measurements.csv").open())
        )
        tasks = [
            (int(r["n"]), int(r["m"]), r["method"], int(r["threads"]))
            for r in previous
            if r["status"] == "failed_or_timed_out"
        ]
    if args.controlled_n is not None:
        tasks = [(args.controlled_n, 1, "local", 1)]
        if (args.output / "resource_measurements.csv").exists():
            previous = list(
                csv.DictReader((args.output / "resource_measurements.csv").open())
            )
    rows = [r for r in previous if r["status"] != "failed_or_timed_out"]
    for n, m, method, threads in tasks:
        row = dict(estimate(n, m), method=method, threads=threads)
        expected = row[
            ("joint" if method == "joint" else "local") + "_grad_estimate_bytes"
        ]
        controlled = args.controlled_n == n
        if expected > cap and not controlled:
            row.update(status="skipped_memory_estimate", memory_cap_bytes=int(cap))
        else:
            cmd = [
                sys.executable,
                __file__,
                "--child",
                "--n",
                str(n),
                "--m",
                str(m),
                "--method",
                method,
                "--threads",
                str(threads),
            ]
            start = time.perf_counter()
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            peak = 0
            termination = None
            while proc.poll() is None:
                try:
                    peak = max(peak, psutil.Process(proc.pid).memory_info().rss)
                except psutil.Error:
                    pass
                if peak > cap:
                    termination = "memory_limit"
                    proc.kill()
                    break
                if time.perf_counter() - start > args.timeout:
                    termination = "time_limit"
                    proc.kill()
                    break
                time.sleep(0.05)
            out, err = proc.communicate()
            if proc.returncode == 0:
                row.update(json.loads(out.strip().splitlines()[-1]))
            else:
                row.update(
                    status=termination or "failed_or_timed_out", error=err[-1000:]
                )
            row.update(
                peak_rss_bytes=peak,
                process_wall_seconds=time.perf_counter() - start,
                controlled_extension=controlled,
                memory_cap_bytes=int(cap),
            )
        rows.append(row)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (args.output / "resource_measurements.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(
            json.dumps(
                {
                    k: row.get(k)
                    for k in (
                        "n",
                        "m",
                        "method",
                        "threads",
                        "status",
                        "value_seconds",
                        "weights_grad_seconds",
                        "peak_rss_bytes",
                    )
                }
            ),
            flush=True,
        )
    (args.output / "estimates.json").write_text(
        json.dumps([estimate(n, m) for m in (1, 2) for n in range(1, 15)], indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("resources"))
    parser.add_argument("--max-n", type=int, default=10)
    parser.add_argument("--max-memory-gib", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument(
        "--controlled-n",
        type=int,
        default=None,
        help="Probe only this local m=1 n, bypassing the analytic estimate; enforce RSS/time limits.",
    )
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--method", choices=("local", "joint"), default="local")
    args = parser.parse_args()
    child(args) if args.child else main(args)
