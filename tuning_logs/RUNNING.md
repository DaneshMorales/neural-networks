# Running and inspecting the study

`controller.py` reads `queue.json` and runs two workers by default (`--workers 2`). Each entry is one trial using the existing
Model, optimizer and continuation interfaces. It skips finished trials, checks
its worker every five seconds and writes `heartbeat.json`. Atomic checkpoints
are saved about every 30 seconds. One failed trial is resumed once; another
failure is recorded and the queue continues. An hourly CSV records health.
Only this study's worker is restarted. Existing notebook processes are untouched.

Run with the same environment used by the probes:

```sh
export PYTHONPATH=/path/to/neural-networks
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/a/writable/matplotlib/cache
python controller.py --workers 2
```

`session.json` holds absolute UTC start, training cutoff and reporting deadline.
For a new session, set new times and a new output folder before launching it.
`source_snapshot/` holds the study's model/optimizer/CI sources. Changes to the
live repository therefore do not change later trials in this comparison.

## Trial fields

| Field | Meaning |
| --- | --- |
| `id`, `experiment`, `variant` | Unique run name, comparison ID and readable setting label. |
| `n`, `m`, `nh`, `p_start`, `seed` | Problem size, RBM width, initial noise and reproducible seed. |
| `optimizer` | Flat config passed to `generateOptimizer`, including `optimizerType`. |
| `policy` | `type: grad` plus GradPolicy kwargs, `type: naive` plus NaivePolicy kwargs, or null. Study-only `grad_reserve` is documented below. |
| `warmup_epochs` | Updates at fixed p before attaching a fresh continuation policy; default 0. |
| `max_seconds` | Active wall-time budget, including periodic checkpoint/logging overhead. |
| `max_epochs`, `max_calls` | Total completed-update and objective-call ceilings for this trial; preserved on resume. |
| `threads` | Torch threads per worker; default 1. |
| `initial_checkpoint` | Optional `witness.pt` with matching dimensions; loads its weights. |
| `embed_checkpoint` | Optional smaller raw-qubit RBM witness; mutually exclusive with initial_checkpoint. Extra units begin unused; see the transfer rules below. |
| `use_checkpoint_p` | Default true; also start from that witness's p. |
| `initial_jitter` | Extra Gaussian noise added to each initialized/copied parameter; standard deviation 0 by default. Zero preserves the initializer, not zero weights. |
| `ci_margin` | Accepted CI in bits; default 1e-7, above numerical zero. |
| `training_deadline_utc` | Absolute UTC cutoff; set a new future time when replaying a config. |
| `checkpoint_every_seconds` | Save after an update when this interval has elapsed; default 30 seconds. |
| `disabled`, `skip_reason` | Disabled queue entries are untested; the reason records why they were replaced or deferred. |

One full update can cross a wall-time limit. Final checkpointing and witness
validation add recorded time after training stops. `training_seconds`,
`total_seconds`, objective calls and validation calls make this visible.

## Files worth opening

- `HANDOVER.md`, `EXPERIMENTS.md`: central observation, measured lessons and next decisions.
- `milestones.csv`, `runs.csv`, `best_by_n.csv`: progress, trials and best observed witnesses.
- `continuation_diagnostics.csv`: residual CI, cap use, prediction differences, site diversity and scout retention.
- `p_steps.csv`: every accepted p change with its fixed-weight dCI/dp, predicted CI and actual rescored CI. Each trial also has its own p_steps.csv after analysis.
- `trials/<id>/config.json`, `progress.csv`: exact inputs and every epoch's cached scores.
- `trials/<id>/history.pt`: all Bee candidate weights/CI/site IDs, retained sites, radii, p events and policy logs. Adam trials also retain every flattened gradient and weight vector, without live graphs.
- `trials/<id>/witness.pt`, `witness.json`: weights, positive-CI bracket and independent validation.
- `trials/<id>/resume.pt`: optimizer/policy state and random generators for recovery.
- `hourly_checkins.csv`, `events.jsonl`: health checks, starts, finishes and any retry.
- `plots/tuning_summary.png`: latest compact dashboard, rendered after a batch.
- `plots/recommended_adam_training.png`: representative recommended n=5 run; CI/continuation and all 96 signed parameter gradients, including every bias. The adjacent JSON records each tensor's gradient magnitudes; its white phase-visible-bias block is near numerical zero, not omitted data.
- `plots/study_progress.png`: threshold records over real study time. Worker activity is the time-weighted five-minute mean, with exact transitions retained in events.jsonl and plotted means in worker_utilization_5min.csv.

Run `python analyze_runs.py` and `python summarize.py` after a batch. These read
saved data; they do not train. Fixed Bell/repetition controls in
`resources/reference_states.csv` are direct states, not trained RBMs or upper
bounds on what optimization can achieve.

`experimental_policies.py` adds `grad_reserve`: it follows GradPolicy but can
spend CI already above `reserve_multiple * target_ci` (default multiple 10)
without demanding another improvement first. This tests the measured high-CI
stall. It keeps the same slope, CI, step-cap and p-ceiling checks. The existing
GradPolicy code and defaults are unchanged; every use is labelled in configs.

The controller waits if available RAM falls below 1.5 GiB and terminates a worker if its sampled RSS exceeds 2 GiB by default. Worker RSS is checked every five seconds; this is a monitored guard, not an OS allocation limit. `heartbeat.json` lists every active worker and checkpoint age. Create `stop_after_current.flag` for a clean stop after active trials; remove it before restarting. Worker wall times overlap: their sum is compute use, not the study’s elapsed eight-hour time.

Adam records store signed dCI/dθ at the pre-update weights and p. `position` is the current weight vector after that update; `best_position`, `best_p` and `best_ci` describe the incumbent after continuation. `initial_position` and `parameter_info` preserve the starting vector and every named weight/bias range. A p-step prediction uses the old incumbent’s slope; the refreshed best may be a different site, so a prediction difference is not necessarily a derivative error.

The original progress.csv dci_dp field can be blank on a p-change epoch because its last summary is the post-change refresh. The pre-change derivative remains in history.pt/p_history and is exposed directly in the derived p_steps.csv. The original epoch CSV is retained unchanged.

## Score meanings

| Field/file | Exact meaning |
| --- | --- |
| `final_p`, `final_ci` | Last noise setting and its CI-selected incumbent score. |
| `threshold_p`, `witness.pt` | Best frozen-weight bracket among the last eight p-stage winners, the maximum-CI stage, the incumbent and final retained sites. This pool can choose another site. |
| `endpoint_model.pt` | The actual CI-selected incumbent at the end; exported when plotting saved states. |
| `archive_audit*.json` | Separate tests of historical candidates. The baseline identifies whether they must beat a common record or their own trial’s reported retained-state result. |
| `fine_pool_witness.pt`, `fine_pool_check.json` | Selected finalists have their SAME retained candidate pool rechecked at 1e-8 to resolve ties from the 1e-6 sweep. This is numerical selection, not additional training. Root validation entries end in `_fine_pool`. |
| Constructed controls | Specified parameter initializations, kept separate from search discoveries. |

For fixed-p trials, the validation pool contains the incumbent and final sites. Earlier references to an “endpoint threshold” in the audit filename mean this reported pool result; they do not mean the single CI-selected incumbent. All original weights and scores remain available.

`width_screen.csv` lists every architecture setting and the exact run ID supplying its result. Reused configurations are marked explicitly; they are not counted as new independent seeds. `make_width_screen.py --hold` prepares this table without launching those new trials.

## Transfers to larger models

`embed_checkpoint` is mutually exclusive with `initial_checkpoint`. It copies a smaller raw qubit RBM into a model with m/n/nh at least as large. Added reference/input qubits start independently in |+>; added hidden rows are zero. The verified transfer preserves CI and dCI/dp before training. Extra qubits are initially unused; a transferred result is labelled separately from a cold search or a newly discovered larger code.

`initial_jitter` adds independent Gaussian noise after cold initialization or checkpoint copying. Its standard deviation must be finite and nonnegative; zero keeps the original initializer. Added noise changes an embedded state and is outside the exact-preservation claim. It is recorded in initialization.json. Bounded optimizers still require the resulting weights to lie within their configured bounds. `use_checkpoint_p` also applies to embedded checkpoints. Current raw models do not force maximal reference entanglement; m=2 results must report reference entropy and identify an unused extra reference when applicable.

E07b refreshes selected transfers from the strongest later parents. It runs one Adam step at lr=0 solely to use the existing driver and checks that the initial and final weights are identical. These three transfer checks are counted separately from optimization in resources/artifact_audit.json; they are not independent discoveries.

In comparisons.csv, a valid witness means CI≥1e-7 somewhere on its frozen-state p curve. This can be FAR below the requested starting p. positive_training_rate instead counts runs that actually observed CI≥1e-7 during optimization at a visited p; trials_reaching_p00634 counts the high-threshold goal. Always read these rates with the conditional threshold median. A physically valid weak state is not a successful near-threshold training run.

collect_verified.py indexes the independently checked, 1e-8 saved-state brackets in verified_candidates.csv and verified_best_by_n.csv. Those tables name cold, copied and embedded starts separately and link the exact weights/config/check. They exclude direct constructed controls. best_by_n.csv and the study-time plot instead retain the original 1e-6 trial brackets, so later numerical refinement is not presented as extra training progress.

threshold_goals.json defines rounded progress milestones per n: 0.0630 for n=1/2, 0.06335 for n=3/4, 0.0634 for n>=5. They distinguish the strongest observed basin families and are not upper bounds. comparisons.csv reports problem_goal_rate against these milestones; the explicit p00634 column remains a separate fixed target. This avoids treating the same p goal as meaningful for every problem size.

Run `python collect_verified.py --export` to copy the current best finely checked weights into `checkpoints/m1_n5/` (and each other completed m/n). Each folder has witness.pt, its check, the final training config, source.json and training_pipeline.json. The pipeline lists the exact original-search, finishing and transfer configs in order; checkpoint paths record their original locations and must be adjusted if retraining elsewhere. These small exports can be copied without the large histories/resume files. To recheck on another machine, run `python validate_saved.py checkpoints/m1_n5/witness.pt --output recheck`; use the same source snapshot and dependencies. Exporting never removes the original trial histories.

`python audit_artifacts.py` checks the 36 recorded source hashes, required trial files and exported checkpoint copies without reading the large histories. It writes resources/artifact_audit.json with errors, pending trials and separate elapsed worker time. This integrity check complements the numerical checks; it does not recompute CI.
