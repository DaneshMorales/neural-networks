"""Derive continuation/breadth diagnostics and explicit p-step CSVs after training.

The diagnostic CI target is 1e-6 when no continuation policy is configured.
Raw history.pt/progress.csv files are never changed.
"""

import csv
import json
from pathlib import Path

import torch

from models.nn_state import Model

ROOT = Path(__file__).resolve().parent
ANALYSIS_VERSION = 2
STEP_FIELDS = [
    "id",
    "m",
    "n",
    "nh",
    "seed",
    "epoch",
    "p_before",
    "p_after",
    "p_step",
    "ci_before",
    "ci_after",
    "dci_dp",
    "predicted_ci",
    "objective_version",
]


def write_steps(directory, config, steps):
    """Expose every accepted p change, including its pre-change derivative."""
    with (directory / "p_steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
        writer.writeheader()
        for step in steps:
            writer.writerow(
                {
                    key: config.get(key, 1 if key == "m" else None)
                    for key in ["id", "m", "n", "nh", "seed"]
                }
                | step
            )


def mean(values):
    return sum(values) / len(values) if values else None


def analyze(directory):
    config = json.loads((directory / "config.json").read_text())
    history = torch.load(
        directory / "history.pt", map_location="cpu", weights_only=False
    )
    updates = history["history"]
    steps = history["p_history"]
    write_steps(directory, config, steps)
    policy = config.get("policy") or {}
    target = policy.get("target_ci", 1e-6)
    maximum = policy.get("max_step")
    post = [s["ci_after"] for s in steps]
    near = [h["best_objective"] for h in updates if h["p"] >= 0.06]
    row = dict(
        analysis_version=ANALYSIS_VERSION,
        id=config["id"],
        n=config["n"],
        m=config.get("m", 1),
        nh=config["nh"],
        diagnostic_target_ci=target,
        policy_type=policy.get("type"),
        mean_post_step_ci=mean(post),
        max_post_step_ci=max(post) if post else None,
        negative_p_steps=sum(ci < 0 for ci in post),
        capped_p_step_fraction=(
            None
            if not steps or not maximum
            else sum(s["p_step"] >= maximum * (1 - 1e-7) for s in steps) / len(steps)
        ),
        mean_prediction_error=mean(
            [
                s["ci_after"] - s["predicted_ci"]
                for s in steps
                if s["predicted_ci"] is not None
            ]
        ),
        mean_ci_at_p_ge_006=mean(near),
        fraction_updates_ci_above_10target=sum(
            h["best_objective"] > 10 * target for h in updates
        )
        / len(updates),
        final_wait_since_p_step=len(updates) - (steps[-1]["epoch"] if steps else 0),
    )
    if updates and "evaluations" in updates[0]:
        scout_calls = 0
        retained_scouts = 0
        restarts = 0
        for h in updates:
            samples = h["evaluations"]
            retained = set(h["site_ids"].tolist())
            scouts = {
                int(i)
                for i, k in zip(samples["site_ids"], samples["kinds"])
                if k == "scout"
            }
            scout_calls += len(scouts)
            retained_scouts += len(scouts & retained)
            restarts += len(h["restarted_site_ids"])
        positions = updates[-1]["positions"].double()
        row.update(
            scout_calls=scout_calls,
            retained_scouts=retained_scouts,
            scout_retention_fraction=(
                retained_scouts / scout_calls if scout_calls else None
            ),
            restart_count=restarts,
            final_parameter_site_rms=float(
                positions.var(dim=0, unbiased=False).mean().sqrt()
            ),
            final_mean_radius=float(updates[-1]["neighborhood_radii"].mean()),
        )
    witness = directory / "witness.pt"
    if witness.exists():
        saved = torch.load(witness, map_location="cpu", weights_only=False)
        model = Model(saved["problem"])
        model.setParams(saved["position"])
        with torch.no_grad():
            psi = model.getState()
            prob = psi.abs().square()
            flat = prob.flatten()
            values, indices = flat.topk(min(8, flat.numel()))
            singular = torch.linalg.svdvals(psi).square()
            entropy = float(-(singular * singular.clamp_min(1e-14).log2()).sum())
            dominant = prob.argmax(dim=1)
        state = dict(
            reference_entropy_bits=entropy,
            top_two_probability_mass=float(values[:2].sum()),
            participation_ratio=float(1 / flat.square().sum()),
            dominant_outcomes=[
                dict(
                    reference=int(i) // prob.shape[1],
                    input=int(i) % prob.shape[1],
                    probability=float(v),
                )
                for i, v in zip(indices, values)
            ],
        )
        if config.get("m", 1) == 1:
            state["dominant_input_hamming_distance"] = (
                int(dominant[0]) ^ int(dominant[1])
            ).bit_count()
        row.update(
            reference_entropy_bits=entropy,
            top_two_probability_mass=state["top_two_probability_mass"],
            dominant_input_hamming_distance=state.get(
                "dominant_input_hamming_distance"
            ),
        )
        (directory / "state_diagnostics.json").write_text(json.dumps(state, indent=2))
    (directory / "analysis.json").write_text(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for directory in sorted((ROOT / "trials").iterdir()):
        if not (directory / "summary.json").exists():
            continue
        path = directory / "analysis.json"
        cached = json.loads(path.read_text()) if path.exists() else {}
        rows.append(
            cached
            if cached.get("analysis_version") == ANALYSIS_VERSION
            and (directory / "p_steps.csv").exists()
            else analyze(directory)
        )
        if len(rows) % 25 == 0:
            print(json.dumps(dict(analyzed_trials=len(rows))), flush=True)
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (ROOT / "continuation_diagnostics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        with (ROOT / "p_steps.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
            writer.writeheader()
            for row in rows:
                with (ROOT / "trials" / row["id"] / "p_steps.csv").open() as source:
                    writer.writerows(csv.DictReader(source))
    print(json.dumps({"analyzed_trials": len(rows)}))
