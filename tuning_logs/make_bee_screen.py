"""Append the documented 32-candidate Bee breadth screen from a chosen base run.

Example: python make_bee_screen.py trials/<chosen E02 run>/config.json
Every optimizer setting is written explicitly in bee_screen.csv and queue.json.
The base supplies the problem, continuation policy, runtime and initialization.
"""

import argparse
import copy
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def recipes():
    base = dict(
        n_sites=5,
        n_elite_sites=1,
        n_foragers_site=4,
        n_foragers_elite=8,
        n_scouts=8,
        stagnation_limit=20,
        shrink_factor=0.1,
        initial_ngh=0.1,
        min_param_value=-10.0,
        max_param_value=10.0,
        init_spread=1.5,
    )
    overrides = [
        ("balanced_5sites", {}),
        (
            "concentrated_3sites",
            dict(n_sites=3, n_foragers_site=8, n_foragers_elite=12, n_scouts=4),
        ),
        (
            "many_8sites",
            dict(
                n_sites=8,
                n_elite_sites=2,
                n_foragers_site=2,
                n_foragers_elite=4,
                n_scouts=12,
            ),
        ),
        (
            "scout_heavy",
            dict(n_sites=4, n_foragers_site=2, n_foragers_elite=6, n_scouts=20),
        ),
        (
            "local_only",
            dict(n_sites=4, n_foragers_site=6, n_foragers_elite=14, n_scouts=0),
        ),
        (
            "six_sites",
            dict(
                n_sites=6,
                n_elite_sites=2,
                n_foragers_site=3,
                n_foragers_elite=5,
                n_scouts=10,
            ),
        ),
        ("global_only", dict(stagnation_limit=0)),
    ]
    overrides += [
        (f"radius_{radius:g}", dict(initial_ngh=radius / 10))
        for radius in (0.1, 0.25, 0.5, 2, 4)
    ]
    overrides += [
        (
            f"bounds_{bound:g}",
            dict(min_param_value=-bound, max_param_value=bound, initial_ngh=1 / bound),
        )
        for bound in (3.0, 5.0, 20.0)
    ]
    overrides += [
        (f"initial_spread_{spread:g}", dict(init_spread=spread))
        for spread in (0.25, 0.5, 3)
    ]
    overrides += [
        (f"shrink_{shrink:g}", dict(shrink_factor=shrink)) for shrink in (0.05, 0.2)
    ]
    overrides += [
        (f"stagnation_{wait}", dict(stagnation_limit=wait)) for wait in (10, 50)
    ]
    result = []
    for label, changes in overrides:
        config = dict(base, **changes)
        elite = config["n_elite_sites"]
        calls = (
            config["n_scouts"]
            + elite * config["n_foragers_elite"]
            + (config["n_sites"] - elite) * config["n_foragers_site"]
        )
        assert calls == 32, (label, calls)
        result.append((label, config))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[4101, 4102])
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Write disabled trials for review before launch.",
    )
    args = parser.parse_args()
    base = json.loads(args.base_config.read_text())
    queue_path = ROOT / "queue.json"
    queue = json.loads(queue_path.read_text())
    known = {trial["id"] for trial in queue}
    table = []
    for label, optimizer in recipes():
        row = dict(variant=label, **optimizer)
        row["absolute_radius"] = (
            optimizer["initial_ngh"]
            * (optimizer["max_param_value"] - optimizer["min_param_value"])
            / 2
        )
        row["candidate_calls_per_update"] = 32
        table.append(row)
        for seed in args.seeds:
            trial = copy.deepcopy(base)
            trial.update(
                id=f'E03_n{base["n"]}_{label}_s{seed}',
                experiment="E03",
                variant=label,
                seed=seed,
            )
            trial.pop("disabled", None)
            if args.hold:
                trial["disabled"] = True
            trial["optimizer"] = dict(optimizerType="Bee", seed=seed, **optimizer)
            if trial["id"] not in known:
                queue.append(trial)
                known.add(trial["id"])
    with (ROOT / "bee_screen.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temporary = queue_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(queue, indent=2))
    temporary.replace(queue_path)
    (ROOT / "bee_screen_base.json").write_text(
        json.dumps(dict(source=str(args.base_config), config=base), indent=2)
    )
    print(
        json.dumps(dict(recipes=len(table), seeds=args.seeds, queue_length=len(queue)))
    )
