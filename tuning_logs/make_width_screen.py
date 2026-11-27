"""Prepare the hidden-width screen and reuse exactly matching earlier trials.

Main bounds are +/-20; the nv-width model also gets a +/-10 control. Widths are
ceil(nv/2), nv, 2*nv and 12, with duplicates removed. All settings are listed in
width_screen.csv, including reused run IDs. --hold prepares without launching.
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTS = {1: 0.055, 2: 0.055, 3: 0.063, 4: 0.06, 5: 0.055, 6: 0.06, 7: 0.062}
SECONDS = {1: 30, 2: 90, 3: 90, 4: 90, 5: 90, 6: 180, 7: 180}


def signature(config):
    policy = copy.deepcopy(config.get("policy"))
    if policy and policy["type"] == "grad":
        if policy.get("min_growth_threshold") is None:
            policy["min_growth_threshold"] = policy.get("growth_threshold", 1e-6) / 1000
    comparable = {
        key: config.get(key)
        for key in (
            "n",
            "m",
            "nh",
            "p_start",
            "seed",
            "max_seconds",
            "max_epochs",
            "max_calls",
            "initial_checkpoint",
        )
    }
    comparable.update(
        embed_checkpoint=config.get("embed_checkpoint"),
        initial_jitter=config.get("initial_jitter", 0.0),
        use_checkpoint_p=config.get("use_checkpoint_p", True),
        optimizer=config["optimizer"],
        policy=policy,
        warmup_epochs=config.get("warmup_epochs", 0),
    )
    return json.dumps(comparable, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("--n", nargs="+", type=int, default=list(range(1, 8)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[4101, 4102])
    parser.add_argument("--hold", action="store_true")
    args = parser.parse_args()
    base = json.loads(args.base_config.read_text())
    queue_path = ROOT / "queue.json"
    queue = json.loads(queue_path.read_text())
    existing = {signature(config): config for config in queue}
    rows = []
    added = []
    for n in args.n:
        nv = n + base.get("m", 1)
        rules = {"half": math.ceil(nv / 2), "nv": nv, "double": 2 * nv, "fixed12": 12}
        for nh in sorted(set(rules.values())):
            for bound in ([20.0, 10.0] if nh == nv else [20.0]):
                for seed in args.seeds:
                    trial = copy.deepcopy(base)
                    variant = f"nh{nh}_bounds{bound:g}"
                    trial.update(
                        id=f"E04_n{n}_{variant}_s{seed}",
                        experiment="E04",
                        variant=variant,
                        n=n,
                        nh=nh,
                        p_start=STARTS[n],
                        seed=seed,
                        max_seconds=SECONDS[n],
                    )
                    trial["optimizer"].update(
                        seed=seed,
                        min_param_value=-bound,
                        max_param_value=bound,
                        initial_ngh=1 / bound,
                    )
                    trial.pop("disabled", None)
                    match = existing.get(signature(trial))
                    reused = match is not None
                    if not reused:
                        if args.hold:
                            trial["disabled"] = True
                        added.append(trial)
                        existing[signature(trial)] = trial
                        match = trial
                    rows.append(
                        dict(
                            n=n,
                            m=base.get("m", 1),
                            nv=nv,
                            nh=nh,
                            width_rules="/".join(
                                name for name, value in rules.items() if value == nh
                            ),
                            bounds=bound,
                            absolute_radius=1,
                            p_start=STARTS[n],
                            seed=seed,
                            max_seconds=SECONDS[n],
                            run_id=match["id"],
                            reused=reused,
                            source_experiment=match["experiment"],
                            parameters=2 * (nh * nv + nv + nh),
                        )
                    )
    # Establish even-n baselines early, then fill the rest of the width grid.
    added.sort(
        key=lambda c: (
            0 if c["n"] in (2, 4, 6) and c["nh"] == c["n"] + 1 else 1,
            c["n"],
            c["nh"],
            c["optimizer"]["max_param_value"],
            c["seed"],
        )
    )
    queue.extend(added)
    temporary = queue_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(queue, indent=2))
    temporary.replace(queue_path)
    with (ROOT / "width_screen.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            dict(
                settings=len(rows),
                new_trials=len(added),
                reused=sum(r["reused"] for r in rows),
            )
        )
    )
