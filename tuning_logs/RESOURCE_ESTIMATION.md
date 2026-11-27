# Repeating the resource estimate

Run from this folder, with the repository on `PYTHONPATH` and an environment
containing Torch, QuCumber, psutil and Matplotlib. Choose a NEW output folder
for each machine/run so the study's measurements remain intact:

```sh
export PYTHONPATH=/path/to/neural-networks/tuning_logs/source_snapshot:/path/to/neural-networks
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
mkdir machine_probe_01
export MPLCONFIGDIR="$PWD/machine_probe_01/matplotlib"
python verify_evaluators.py --output machine_probe_01/evaluator_verification.json
python resource_probe.py --output machine_probe_01 --max-n 10 --max-memory-gib 2 --timeout 60
```

To estimate edited live models, use a fresh copy of the harness without source_snapshot and point PYTHONPATH at the live repository. Repeat the evaluator checks and keep the new version/hash record with the measurements. The worker deliberately prefers an existing source_snapshot.

The first command must pass before using the local evaluator. It compares
channel outputs, CI, all parameter gradients and dCI/dp against the repository's
joint-Kraus calculation for m=1,2 and n=1–5. A separate explicit local-Kraus
calculation and a central finite difference provide additional checks.

The probe writes hardware/software details, a CSV of measured seconds and peak
resident memory, and JSON estimates. Each measurement uses a fresh process;
the first evaluation warms caches, and the median of the remaining samples is
reported. Large slow cases may use fewer samples, recorded in the CSV.

## Formulas and limits

For qubits, `nv=m+n`, state dimension `2**(m+n)`, and RBM parameter count
`D=2*(nh*nv+nv+nh)`, including amplitude/phase biases. Complex128 uses 16 bytes:

| Object | Bytes |
| --- | --- |
| One full density matrix | `16 * 4**(m+n)` |
| Current joint Kraus tensor | `16 * 16**n` |
| Candidate weight history | at least `8 * epochs * trials_per_epoch * D` |

Joint Kraus alone needs 16 MiB at n=5, 256 MiB at n=6, 4 GiB at n=7,
and 64 GiB at n=8. These are tensor sizes, **not** process peaks. Gradients,
intermediates, eigenvectors, histories and the Python/Torch runtime add memory.

The local evaluator applies one channel at a time and avoids that joint tensor.
Its exact identity is `N_p(X)=(1-4p)X+2p*I*Tr_qubit(X)`, with the repository's
Pauli probabilities `(1-3p,p,p,p)`. State construction and CI entropy are unchanged.
It lives only in this tuning folder; repository channel code is not replaced.

Preflight estimates deliberately allow extra working memory. A probe is skipped
above the smaller of the requested cap and 45% of currently available RAM.
They are planning estimates, not upper-bound guarantees. Actual peak RSS is
sampled every 50 ms; very brief peaks can be missed. The wall-time limit protects
against a single expensive probe consuming the session.

## Turning measurements into a training budget

Bee trials/update = `scouts + elite_sites*elite_foragers +
(sites-elite_sites)*ordinary_foragers`. Add initial-site scoring, one p-gradient
call/update with GradPolicy, and `sites+1` rescores per p change. Adam uses two
CI evaluations/update, plus its weight backward pass, p probes and p rescores.
Use measured **whole optimizer updates** to confirm these estimates.

Memory-feasible n and useful-in-eight-hours n are different results. Estimate
wall time from measured calls, then run a short representative training segment.
Report actual epochs, calls, seconds, history size and accepted witnesses. Repeat
this process after changing m, dtype, backend, thread count or objective code.

## This machine

This machine has 8 CPU cores, 16 GiB RAM and about 6.4 GiB initially available; Torch 2.0.1, QuCumber 1.3.3, CPU float64/complex128. Joint n=6 reached 1.27 GiB RSS; joint n=7 is excluded. Local m=1 n=9 reached 0.67 GiB and 0.624 s/value; n=10 was skipped by preflight. A later controlled n=10 extension passed at 1.54 GiB peak RSS, 6.36 s/value and 15–16 s/gradient. It used a 2.5 GiB monitored RSS guard and 100-second timeout. The original analytic guard was conservative: it predicted 6.6 GiB for that case. Broad tuning targets n<=7; larger n gets selected trials. See `resources/hardware.json` and `resources/resource_measurements.csv` for every measured case. A memory fit does not imply enough time for useful optimization.

## Measured local cost

m=1, nh=12, one Torch thread. Times are seconds. Weight-gradient timings include their forward pass. The last two columns are estimates with GradPolicy and no p change; logging/checkpoints add cost.

| n | Probe peak RSS (GiB) | One CI value | Weight gradient | Bee update estimate | Adam update estimate |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.25 | 0.0001703 | 0.000527 | 0.005814 | 0.001061 |
| 2 | 0.25 | 0.0001968 | 0.0007525 | 0.006787 | 0.001438 |
| 3 | 0.25 | 0.0002598 | 0.0008016 | 0.008963 | 0.001711 |
| 4 | 0.25 | 0.0003605 | 0.001095 | 0.01254 | 0.00246 |
| 5 | 0.25 | 0.0006675 | 0.002446 | 0.02351 | 0.005267 |
| 6 | 0.26 | 0.005861 | 0.01214 | 0.199 | 0.02944 |
| 7 | 0.29 | 0.01353 | 0.04395 | 0.4789 | 0.1035 |
| 8 | 0.41 | 0.09564 | 0.2389 | 3.308 | 0.5823 |
| 9 | 0.67 | 0.624 | 1.498 | 21.75 | 3.904 |
| 10 | 1.54 | 6.36 | 15.13 | 219.8 | 37.82 |

Probe RSS excludes a growing training history. Near 3,000 updates, the n=7/nh=16 workers were sampled at 0.65/0.67 GiB, versus 0.29 GiB in the nh=12 probe. These are training samples, not measured peaks; see resources/long_worker_rss_sample.json. n=10 has only one sample per timing mode.

## Extending a conservative estimate

The initial guard skipped n=10. Measured n=9 memory justified one isolated extension, which passed. To repeat an extension after inspecting available memory:

```sh
python resource_probe.py --output machine_probe_01 --controlled-n 10 --max-memory-gib 2.5 --timeout 100
```

This runs only local m=1,n=10 and keeps previous rows. It bypasses the analytic estimate, but stops the child at the smaller of the requested RSS cap and 45% of available RAM. The 50 ms sampler can miss brief peaks. Increase n one at a time; do not use this flag to jump to an unmeasured large allocation. n=11 is not tested here: extrapolating the measured n=10 cost suggests roughly 50 seconds/value and around 5–7 GiB working memory, which is unsuitable for this study's broad search. These n=11 figures are estimates, not measurements.

`resources/projected_update_costs.csv` turns the measured one-thread costs into update estimates for the 32-candidate, five-site Bee recipe and Adam. With GradPolicy, a Bee update is approximately `32*value + p_grad`, adding `6*value` for a p change. Adam is approximately `weights_grad + value + p_grad`, adding `2*value` for a p change. Here `weights_grad` and `p_grad` ALREADY include their forward evaluation. Add bookkeeping, logging and checkpoint cost; the CSV is an estimate, not a measured optimizer loop.

To reproduce an optimization trajectory on another machine, use the recorded seed, source snapshot and completed epoch count; a 90-second wall cap permits different update counts on different hardware. Re-evaluating the supplied saved weights does not require retraining.

## Confirm a whole optimizer loop

Use an n that passed the memory probe. This example runs 100 Adam updates from
a cold start, with GradPolicy, in a fresh output folder. Change n/nh together
for the next measured problem. The deadline is reset for the new machine.

```sh
python - <<'PY'
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

config = json.loads(Path("trials/E17_n5_default_cap01_s10001/config.json").read_text())
now = datetime.now(timezone.utc)
config.update(id="machine_update_probe", n=5, nh=6, max_epochs=100,
              max_seconds=120,
              training_deadline_utc=(now + timedelta(minutes=5)).isoformat())
output = Path("resources") / now.strftime("update_probe_%Y%m%d_%H%M%S_%f")
output.mkdir()
input_path = output / "input.json"
input_path.write_text(json.dumps(config, indent=2))
subprocess.run([sys.executable, "trial_worker.py", str(input_path),
                "--directory", str(output)], check=True)
print(output / "summary.json")
PY
```

Read `training_seconds / epochs` and `training_calls / epochs`; validation is
reported separately. These times include initialization/checkpoint overhead,
but exclude Python startup. Repeat on a saved warm model when that is the actual
workload. The study's warm n=7/8 fixed-p Adam runs took about 0.063/0.378 seconds
per update; warm n=9 completed only 121 updates in 301 seconds. GradPolicy adds
a p-gradient probe to each update, so fixed-p polishing timings cannot be used
as continuation timings.
