"""Index finely checked saved states; never treat a transfer as a cold discovery.

Reads validation/*/witness.json, plus the source trial's actual config. Direct
constructed controls live elsewhere. This table contains only verified states;
it does not claim that every state ever evaluated has been rechecked.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selection_name(source):
    """Keep a sweep witness, fine pool and budget-prefix incumbent distinct."""
    if source.name == "fine_pool_witness.pt":
        return "fine retained pool"
    if source.name.startswith("budget_"):
        return "budget prefix incumbent"
    return "original saved witness"


def training_chain(config_path, seen=None):
    """List trial configs from the original search to this saved-state finish.

    Checkpoint paths inside trials identify their parent directly. An external
    starting artifact stays named in the child config; no ancestry is invented.
    """
    seen = set() if seen is None else seen
    config_path = config_path.resolve()
    if config_path in seen:
        raise ValueError(f"Cyclic checkpoint ancestry: {config_path}")
    seen.add(config_path)
    config = json.loads(config_path.read_text())
    parent = config.get("initial_checkpoint") or config.get("embed_checkpoint")
    chain = []
    if parent:
        try:
            trial_id = Path(parent).resolve().relative_to(ROOT / "trials").parts[0]
        except ValueError:
            trial_id = None
        if trial_id:
            chain = training_chain(ROOT / "trials" / trial_id / "config.json", seen)
    return chain + [config]


def export_states(groups):
    """Copy only small verified weights/checks/configs for convenient reuse."""
    for (m, n), row in groups.items():
        destination = ROOT / "checkpoints" / f"m{m}_n{n}"
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["witness"], destination / "witness.pt")
        shutil.copyfile(row["verification"], destination / "witness.json")
        shutil.copyfile(row["configuration"], destination / "training_config.json")
        (destination / "source.json").write_text(json.dumps(row, indent=2))
        chain = training_chain(Path(row["configuration"]))
        (destination / "training_pipeline.json").write_text(json.dumps(chain, indent=2))


def main(export=False):
    candidates = []
    for metadata_path in (ROOT / "validation").glob("*/witness.json"):
        state = json.loads(metadata_path.read_text())
        if not state["verified"] or not state.get("gradient_verified", False):
            continue
        source = Path(state["source_path"])
        try:
            trial_id = source.relative_to(ROOT / "trials").parts[0]
        except ValueError:
            continue
        config_path = ROOT / "trials" / trial_id / "config.json"
        config = json.loads(config_path.read_text())
        chain = training_chain(config_path)
        start_kind = (
            "embedded smaller state"
            if config.get("embed_checkpoint")
            else (
                "copied same-size state"
                if config.get("initial_checkpoint")
                else "cold random start"
            )
        )
        candidates.append(
            dict(
                m=state["problem"]["m"],
                n=state["problem"]["n"],
                nh=state["problem"]["modelSpec"]["nh"],
                threshold_p=state["threshold_p"],
                bracket_high=state["negative_or_below_margin_p"],
                ci_bits=state["threshold_ci"],
                bracket_tolerance=state["bracket_tolerance"],
                ci_margin_bits=state["ci_margin_bits"],
                optimizer=config["optimizer"]["optimizerType"],
                learning_rate=config["optimizer"].get("lr"),
                training_role=(
                    "transfer check; no weight updates"
                    if config["optimizer"].get("lr") == 0
                    else "optimization"
                ),
                selection=selection_name(source),
                start_kind=start_kind,
                p_start=config["p_start"],
                initial_jitter=config.get("initial_jitter", 0.0),
                reference_entropy_bits=state.get("reference_entropy_bits"),
                reference_numerical_rank=state.get(
                    "reference_numerical_rank", state.get("reference_rank_above_1e8")
                ),
                reference_rank_tolerance=state.get("reference_rank_tolerance", 1e-8),
                reference_mass_beyond_two=state.get(
                    "reference_mass_beyond_two",
                    (
                        sum(state["reference_eigenvalues"][2:])
                        if "reference_eigenvalues" in state
                        else None
                    ),
                ),
                source_trial=state["source_trial"],
                training_trial=trial_id,
                first_training_trial=chain[0]["id"],
                training_stages=" -> ".join(stage["id"] for stage in chain),
                configuration=str(config_path),
                witness=str(metadata_path.with_suffix(".pt")),
                verification=str(metadata_path),
                checked_utc=state["checked_utc"],
            )
        )
    candidates.sort(key=lambda r: (r["m"], r["n"], r["start_kind"], r["threshold_p"]))
    write_csv(ROOT / "verified_candidates.csv", candidates)
    groups = {}
    for row in candidates:
        key = (row["m"], row["n"])
        if key not in groups or row["threshold_p"] > groups[key]["threshold_p"]:
            groups[key] = row
    write_csv(ROOT / "verified_best_by_n.csv", [groups[key] for key in sorted(groups)])
    if export:
        export_states(groups)
    print(
        json.dumps(
            dict(
                checked_states=len(candidates),
                best=[
                    dict(
                        m=r["m"], n=r["n"], p=r["threshold_p"], source=r["source_trial"]
                    )
                    for _, r in sorted(groups.items())
                ],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Copy best checked weights into checkpoints/m<M>_n<N>/.",
    )
    main(parser.parse_args().export)
