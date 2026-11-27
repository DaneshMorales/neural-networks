"""Queue the predeclared Adam, transfer, and m=2 follow-ups.

All times are per trial. Cold Adam uses the same model seeds as Bee. Transfers
start from the verified n=5 state at p=.0634; they are never counted as new cold
search successes. Existing IDs are left alone. Writes queue.json atomically.
"""

import copy
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "validation/E05b_n5_best_bee_lr0.03_epoch300/witness.pt"


def prepare():
    base = json.loads((ROOT / "trials/E03_n5_bounds_20_s4102/config.json").read_text())
    queue = json.loads((ROOT / "queue.json").read_text())
    existing = {c["id"] for c in queue}
    additions = []

    def add(identifier, experiment, variant, **values):
        trial = copy.deepcopy(base)
        trial.update(id=identifier, experiment=experiment, variant=variant, **values)
        trial["optimizer"]["seed"] = trial["seed"]
        if trial["optimizer"]["optimizerType"] == "Adam":
            trial["optimizer"].pop("seed", None)
        if identifier not in existing:
            additions.append(trial)
            existing.add(identifier)
        return trial

    # Short transfer controls first: isolate added capacity from finding a basin.
    for n, m, nh, seconds in [
        (7, 1, 8, 180),
        (8, 1, 9, 300),
        (9, 1, 10, 300),
        (5, 2, 7, 90),
    ]:
        for seed in [5101, 5102]:
            add(
                f"E07_warm_m{m}_n{n}_adam_s{seed}",
                "E07",
                "embedded_n5_adam_jitter0.001",
                n=n,
                m=m,
                nh=nh,
                seed=seed,
                p_start=0.0634,
                max_seconds=seconds,
                max_epochs=300,
                initial_jitter=0.001,
                embed_checkpoint=str(SOURCE),
                use_checkpoint_p=False,
                optimizer=dict(
                    optimizerType="Adam", lr=0.01, backprop_through_updates=False
                ),
                policy=None,
            )
        # One exact-transfer Bee control; different random starts live around it.
        if n <= 8:
            policy = copy.deepcopy(base["policy"])
            policy["type"] = "grad_reserve"
            # Adam polishing moved one source coordinate to -20.324. Preserve
            # the source exactly; use +/-25 with the same absolute radius 1.
            warm_bee = copy.deepcopy(base["optimizer"])
            warm_bee.update(
                min_param_value=-25.0, max_param_value=25.0, initial_ngh=0.04
            )
            add(
                f"E07_warm_m{m}_n{n}_bee_s5101",
                "E07",
                "embedded_n5_bee_reserve",
                n=n,
                m=m,
                nh=nh,
                seed=5101,
                p_start=0.0634,
                max_seconds=seconds,
                max_epochs=30000,
                initial_jitter=0,
                embed_checkpoint=str(SOURCE),
                use_checkpoint_p=False,
                policy=policy,
                optimizer=warm_bee,
            )
    # Largest selected cold tests: few expensive updates, explicitly a pilot.
    for seed in [5101, 5102]:
        add(
            f"E07_cold_m1_n8_bee_s{seed}",
            "E07",
            "cold_n8_bee",
            n=8,
            m=1,
            nh=9,
            seed=seed,
            p_start=0.062,
            max_seconds=300,
        )

    # Adam-only controls: time budget applies even when far from a good basin.
    for n in [3, 5, 7]:
        for p in [0.02, 0.055, 0.062]:
            for lr in [0.003, 0.01, 0.03]:
                for seed in [4101, 4102]:
                    add(
                        f"E05c_n{n}_p{p:g}_lr{lr:g}_s{seed}",
                        "E05c",
                        f"cold_adam_lr{lr:g}",
                        n=n,
                        m=1,
                        nh=n + 1,
                        seed=seed,
                        p_start=p,
                        max_seconds=90,
                        max_epochs=50000,
                        optimizer=dict(
                            optimizerType="Adam", lr=lr, backprop_through_updates=False
                        ),
                    )

    # m=2 is secondary. Keep the Bee recipe fixed while changing the start p.
    for n in [3, 5]:
        for p in [0.04, 0.055, 0.062]:
            for seed in [5101, 5102]:
                add(
                    f"E08_m2_n{n}_p{p:g}_s{seed}",
                    "E08",
                    "cold_m2_bee",
                    n=n,
                    m=2,
                    nh=n + 2,
                    seed=seed,
                    p_start=p,
                    max_seconds=90 if n == 3 else 120,
                )
    queue.extend(additions)
    temporary = ROOT / "queue.json.tmp"
    temporary.write_text(json.dumps(queue, indent=2))
    temporary.replace(ROOT / "queue.json")
    rows = [
        dict(
            id=c["id"],
            experiment=c["experiment"],
            n=c["n"],
            m=c["m"],
            nh=c["nh"],
            p_start=c["p_start"],
            seed=c["seed"],
            optimizer=c["optimizer"]["optimizerType"],
            max_seconds=c["max_seconds"],
            max_epochs=c["max_epochs"],
            transferred=bool(c.get("embed_checkpoint")),
        )
        for c in additions
    ]
    if rows:
        with (ROOT / "followup_screen.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(
        json.dumps(
            dict(
                added=len(additions),
                maximum_worker_minutes=sum(c["max_seconds"] for c in additions) / 60,
            )
        )
    )


if __name__ == "__main__":
    prepare()
