"""Refresh selected_states.json from the local saved training runs. No training is performed."""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from torch.nn.utils import vector_to_parameters

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
DANESH = CORE.parent
PROJECT = DANESH.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(CORE))

from ff_core_support import depol_score_weights
from utils.channels import depolarizingKraus, generalizedAmplitudeDampingKraus
from utils.entropies import ci_rate
from utils.ff_state import Cosine, getState, initialize_nn_state

torch.set_num_threads(1)
reference = json.loads((CORE / 'reference_runs.json').read_text())
published = json.loads((CORE / 'published_codewords.json').read_text())

# One highest saved coherent-information rate per setting and search family.
family_winners = {}
def keep(channel, n, setting, gamma, family, rate, state, seed, parameters, source):
    state = torch.as_tensor(state).detach().cpu().to(torch.complex128)
    if state.ndim == 1:  # Archived Schmidt models sometimes store only the diagonal.
        state = torch.diag(state)
    if state.ndim != 2 or state.shape[1] != 2**n or abs(state.norm().item() - 1) > 1e-7:
        raise ValueError(f"Unexpected state shape or normalization in {source}")
    key = (channel, n, setting, family)
    record = dict(channel=channel, n=n, N=setting if channel=="GAD" else None,
                  p=setting if channel=="depolarizing" else None, gamma=gamma,
                  family=family, rate=float(rate), state=state / state.norm(),
                  seed=int(seed), parameters=int(parameters), source=str(source))
    if key not in family_winners or record["rate"] > family_winners[key]["rate"]:
        family_winners[key] = record

gad_points = {(p["n"], p["N"]): p for p in reference["gad"]["points"]}
for model in reference["gad"]["models"]:
    n, bath, width = model["n"], model["N"], model["width"]
    seed, weights = model["seed"], model["weights"]
    net, labels, _ = initialize_nn_state(n, 1, [(width,Cosine),(width,torch.nn.Tanh)],
                                         "cartesian", seed, state_structure="symmetric")
    with torch.no_grad():
        vector_to_parameters(torch.tensor(weights, dtype=torch.float64), net.parameters())
        state = getState(net, labels)
    keep("GAD", n, bath, gad_points[n,bath]["gamma"], f"symmetric {len(weights)}", model["best"],
         state, seed, len(weights), "core_experiments/reference_runs.json#" + model["checkpoint_id"])

for family, models in [("primary replication", reference["depolarizing"]["primary"].values()),
                       ("compact replication", reference["depolarizing"]["compact"])]:
    for model in models:
        cfg = model["config"]
        rate, state = depol_score_weights(cfg, model["weights"])
        assert abs(rate - model["rate"]) < 1e-10
        keep("depolarizing", cfg["n"], cfg["p"], None, family, model["rate"], state,
             cfg["seed"], len(model["weights"]), f"core_experiments/reference_runs.json#{family}/{cfg['n']}")

# Finished trials from the new overnight experiment. Partial refinement checkpoints lack a final state.
overnight = CORE / "overnight_ff_results"
for folder in sorted(overnight.glob("overnight_*")):
    for path in sorted(folder.glob("*.pt")):
        run = torch.load(path, map_location="cpu", weights_only=True)
        if run.get("done") and "psi_RA" in run:
            size = run["parameters"]
            family = "symmetric 9" if size == 9 else f"overnight raw {size}"
            keep("GAD", run["n"], run["N"], run["gamma"], family, run["rate"], run["psi_RA"],
                 run["seed"], size, path.relative_to(DANESH))

manual = DANESH / "manual_ff_results"
felix_runs = manual / "gad3_felix_pso_pattern_v1"
for path in sorted(felix_runs.glob("*.pt")):
    run = torch.load(path, map_location="cpu", weights_only=True)
    if run.get("done"):
        cfg = run["settings"]
        keep("GAD", 3, cfg["N"], cfg["gamma"], "historical Felix-style raw 182", run["rate"],
             run["psi_RA"], cfg["seed"], len(run["weights"]), path.relative_to(DANESH))

# Same six-bit, full-reference comparison, also including the other fresh raw search architectures.
for summary in sorted((manual / "gad3_overnight_raw_v1").glob("*/summary.csv")):
    with summary.open() as stream:
        fresh = [r for r in csv.DictReader(stream) if r["lane"] == "fresh" and r["status"] == "ok"]
    for family, eligible in [("historical raw any reference", fresh),
                             ("historical raw full reference", [r for r in fresh if int(r["m"]) == 3])]:
        if eligible:
            row = max(eligible, key=lambda r: float(r["rate"]))
            path = summary.parent / (row["trial"] + ".pt")
            run = torch.load(path, map_location="cpu", weights_only=True)
            parameters = sum(a.numel() for a in run["state_dict"].values())
            keep("GAD", 3, float(row["N"]), float(row["gamma"]), family,
                 run["rate"], run["psi_RA"], int(row["seed"]), parameters, path.relative_to(DANESH))

# Check the earlier trial ledgers as well. Load only the winning checkpoint in each group.
def read_ledger(folder, home_archive=False):
    table = folder / "trials.csv"
    if not table.exists():
        return
    best = {}
    with table.open() as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "complete" or not row["best_rate"]:
                continue
            n = int(row["n"])
            case = row["case_id"] if home_archive else row["case"]
            channel = "GAD" if case.startswith("GAD") else "depolarizing"
            m = int(row["m"] if home_archive else row["n_ref"])
            setting = float(row["N"] if channel=="GAD" else row["p"])
            groups = ["ledger winner"]
            if channel == "GAD" and m == n:
                groups.append("ledger full reference")
            for family in groups:
                key = (channel, n, setting, family)
                if key not in best or float(row["best_rate"]) > float(best[key]["best_rate"]):
                    best[key] = row
    for (channel,n,setting,family), row in best.items():
        if home_archive:
            path = folder / "models" / (row["id"] + ".pt")
        else:
            path = folder / (row["id"] + "-" + row["attempt"][:12] + ".pt")
        run = torch.load(path, map_location="cpu", weights_only=True)
        gamma = float(row["gamma"]) if channel=="GAD" else None
        # The home ledger stores its own best-state score. The earlier ledger stores the score in CSV.
        rate = float(row["best_rate"])
        if "best_rate" in run:
            assert abs(rate-run["best_rate"]) < 1e-10
        keep(channel, n, setting, gamma, family, rate, run["best_state"], row["seed"],
             run["best_weights"].numel(), path if home_archive else path.relative_to(DANESH))

read_ledger(DANESH / "ff_results")
FULL_ARCHIVE = Path.home() / "ff_overnight_results"
read_ledger(FULL_ARCHIVE, home_archive=True)
candidates = list(family_winners.values())


# Seed 108 has a separate, documented after-training bit flip and Schmidt reweighting.
control = published["seed108"]
for state_key, rate_key, family in [
    ("raw_psi","raw_rate","seed 108 original"),
    ("postprocessed_psi","postprocessed_rate","seed 108 postprocessed"),
]:
    z = torch.tensor(control[state_key], dtype=torch.float64)
    state = torch.complex(z[...,0], z[...,1])
    candidates.append(dict(channel="GAD",n=3,N=.1,p=None,gamma=.44035,seed=108,parameters=182,
                           source="core_experiments/published_codewords.json#seed108/"+state_key,
                           family=family,rate=control[rate_key],state=state,diagnostic=True))

# Rescore each chosen state on the original channel before saving it.
for row in candidates:
    state = row.pop("state")
    if row["channel"] == "GAD":
        kraus = generalizedAmplitudeDampingKraus(gamma=row["gamma"], N=row["N"])
    else:
        kraus = depolarizingKraus(p=row["p"])
    actual = ci_rate(state, kraus, row["n"]).item()
    if abs(actual-row["rate"]) > 1e-9:
        raise ValueError(f"Stored and rescored rates differ for {row['source']}: {row['rate']} and {actual}")
    row["rescored_rate"] = actual
    row["state"] = {"real":state.real.tolist(), "imag":state.imag.tolist()}
    row["preferred"] = row["family"] in ("symmetric 74", "primary replication")
    row["align_depol"] = row["family"] == "primary replication"

as_of = datetime.now(ZoneInfo("America/Toronto")).strftime("%Y-%m-%d %H:%M %Z")
scope = ("Completed checkpoints in the archived symmetric grid and documented depolarizing runs, "
         "both training ledgers, the historical raw GAD sweeps, and the overnight 9-, 26- and "
         "182-parameter study. Fresh-search winners are selected by CI at fixed channel parameters. "
         "The seed-108 controls are included separately. A checkpoint may win multiple categories.")
data = dict(as_of=as_of, scope=scope, states=candidates)
(HERE / "selected_states.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False))
print(f"{len(candidates)} candidate states saved at {as_of}.")
