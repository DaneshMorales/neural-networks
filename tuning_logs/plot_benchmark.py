"""Compare equal seeded training with no plot, redraws each 100, or final-only."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time


def child(args):
    import matplotlib.pyplot as plt
    import torch
    from models.nn_state import Model
    from objectives import compute_ci, problem
    from optimizer import generateOptimizer, GradPolicy, BeePlotter

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(331)
    config = dict(
        optimizerType="Bee",
        n_sites=4,
        n_elite_sites=1,
        n_foragers_site=4,
        n_foragers_elite=8,
        n_scouts=8,
        initial_ngh=0.1,
        init_spread=1,
        seed=331,
    )
    kwargs = dict(
        update_every=100,
        display=False,
        ci_vs_p=True,
        p_vs_epoch=True,
        weight_bands=args.preset == "full",
        site_candles=args.preset == "full",
        site_distances=args.preset == "full",
        site_radii=args.preset == "full",
        parameters_per_page=None,
        candle_every=1,
    )
    plotter = BeePlotter(**kwargs) if args.mode == "every100" else None
    optimizer = generateOptimizer(
        Model(problem(3, 4, 0.04)),
        config,
        objective=compute_ci,
        continuationPolicy=GradPolicy(max_step=0.002, max_p=0.085),
        graphingPolicy=plotter,
    )
    start = time.perf_counter()
    optimizer.train(args.epochs, showProgress=False)
    training = time.perf_counter() - start
    start = time.perf_counter()
    if args.mode == "final":
        plotter = BeePlotter(**kwargs)
        plotter.start(optimizer)
    final = time.perf_counter() - start
    row = dict(
        mode=args.mode,
        preset=args.preset,
        epochs=args.epochs,
        training_seconds=training,
        final_plot_seconds=final,
        total_seconds=training + final,
        renders=0 if plotter is None else plotter.renderCount,
        final_p=optimizer.currentP,
        final_ci=optimizer.bestValue,
    )
    if plotter is not None:
        plotter.figure.savefig(
            args.output / f"example_{args.preset}_{args.mode}.png", dpi=100
        )
        plt.close(plotter.figure)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child", action="store_true")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--mode", default="none")
    p.add_argument("--preset", default="ci")
    p.add_argument("--output", type=Path, default=Path("resources/plot_benchmark"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.child:
        child(args)
    else:
        rows = []
        for preset in ("ci", "full"):
            for mode in ("none", "every100", "final"):
                for repeat in range(2):
                    result = subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--child",
                            "--epochs",
                            str(args.epochs),
                            "--mode",
                            mode,
                            "--preset",
                            preset,
                            "--output",
                            str(args.output),
                        ],
                        text=True,
                        capture_output=True,
                        timeout=180,
                    )
                    if result.returncode:
                        print(result.stderr[-2000:], flush=True)
                        raise SystemExit(result.returncode)
                    row = json.loads(result.stdout.strip().splitlines()[-1])
                    row["repeat"] = repeat + 1
                    rows.append(row)
                    with (args.output / "measurements.csv").open("w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(row))
                        w.writeheader()
                        w.writerows(rows)
                    print(json.dumps(row), flush=True)
