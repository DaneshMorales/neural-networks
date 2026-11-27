# Central observation

The working observation is that a large CI at low p can lead toward a local
maximum whose CI falls quickly as p increases. The CI landscape also contains
saddle points. A low-p winner can therefore be a poor threshold winner.

Continuation treats the trained model as a changing state. Advance p often
enough to keep CI low and positive, allowing the changing gradient to redirect
the search toward states that survive more noise. Bees should keep exploring
widely; fast collapse onto one low-p basin may work against this aim.

**Tuning target:** the highest verified positive-CI p, with a low, roughly flat,
steadily declining best-CI-versus-p envelope. High early CI alone is not a success.
This is the hypothesis guiding the experiments; each comparison must test it.

A fixed-state control shows the ranking change in the same m=1,n=5 space: at p=0.02, a one-input Bell state has CI=0.577 bits versus 0.440 for five-input repetition. At p=0.0634, their CI values are −0.003350 and +0.000341 bits. See [the control plot](plots/central_observation_controls.png). This supports the observation; it does not establish which search policy finds the better state.

## Outcome

**607 optimization trials, three transfer checks, 36.7 million training CI calls; no tuning-process crashes.** Best checked p: **0.06345201015** at CI≥1e-7 bits. No verified state exceeded this level; it is a lower bound, not a global optimum.

Working n=5 recipe: **Adam, nh=6, p_start=0.02, lr=0.03, no warmup or added initialization noise**. Caps 0.002/0.01 each reached p≥0.06345 on 15/15 paired confirmation seeds. Prefer 0.01 for its smaller median CI hump: 0.00489 versus 0.01697 bits. Added std=0.3 noise gave 12/15 at cap=0.002.

## Best verified witnesses

Values are rounded DOWN. [verified_best_by_n.csv](verified_best_by_n.csv) gives exact brackets and weights; linked pipelines give every config. These are best saved states, not proven best hyperparameters at every n.

| m | n | nh | Accepted p | Origin |
| --- | --- | --- | --- | --- |
| 1 | 1 | 2 | 0.063096531 | [Cold Bee](checkpoints/m1_n1/training_pipeline.json) |
| 1 | 2 | 6 | 0.063096531 | [Cold Bee](checkpoints/m1_n2/training_pipeline.json) |
| 1 | 3 | 12 | 0.063376629 | [Cold Bee → Adam](checkpoints/m1_n3/training_pipeline.json) |
| 1 | 4 | 3 | 0.063376581 | [Cold Adam](checkpoints/m1_n4/training_pipeline.json) |
| 1 | 5 | 12 | 0.063451999 | [Cold Bee → Adam](checkpoints/m1_n5/training_pipeline.json) |
| 1 | 6 | 7 | 0.063452010 | [Cold Adam](checkpoints/m1_n6/training_pipeline.json) |
| 1 | 7 | 8 | 0.063452010 | [Cold Bee → Adam](checkpoints/m1_n7/training_pipeline.json) |
| 1 | 8 | 9 | 0.063452010 | [Transfer from m=1, n=6](checkpoints/m1_n8/training_pipeline.json) |
| 1 | 9 | 10 | 0.063452010 | [Transfer from m=1, n=6](checkpoints/m1_n9/training_pipeline.json) |
| 2 | 3 | 5 | 0.063376591 | [Cold Bee → Adam](checkpoints/m2_n3/training_pipeline.json) |
| 2 | 5 | 12 | 0.063451999 | [Transfer from m=1, n=5](checkpoints/m2_n5/training_pipeline.json) |

These are **frozen-weight thresholds**, not the last p visited during training. Brackets are ≤1e-8 wide at CI≥1e-7 bits; independent Kraus CI, physical-state and derivative checks passed. p is per Pauli error: (1−3p,p,p,p). Transfers leave added units unused. m=2 used about one bit of reference entropy, with no demonstrated two-logical-qubit gain.

## Working settings

For m=1/n=5/nh=6, use the original model initializer without added noise, p_start=0.02 and 2,000 Adam updates. Exact problem/optimizer inputs: [example trial](trials/E17_n5_default_cap01_s10001/config.json).

```python
from optimizer import GradPolicy

optimizer_config = {
    "optimizerType": "Adam",
    "lr": 0.03,
    "backprop_through_updates": False,
}
policy = GradPolicy(
    growth_threshold=1e-5, target_ci=1e-6, min_ci=1e-6,
    max_step=0.01, max_p=0.085,
    dynamic_window_decay=True, window_decay=0.9,
    decay_patience=50, min_growth_threshold=1e-8,
)
```

Cheap n=5 screen: 300 continuation updates, then 300 updates in a NEW Adam instance at fixed p=0.0634. It worked on 10/10 tested seeds in about 3.9 training seconds, versus 13 for 2,000 continuation updates, but left a 0.16–0.95e-6 gap. Check positive CI before switching on new seeds; startup/verification are extra.

Bee exploration baseline for n=5: p_start=0.055; five sites (one elite); 8/4 elite/ordinary recruits; eight scouts; bounds ±20; radius 1 (initial_ngh=0.05); init_spread=1.5; shrink_factor=0.1; stagnation_limit=20. Use the policy above with cap=0.002. It found the strong basin once in five seeds at each tested width. [Exact config](trials/E03_n5_bounds_20_s4102/config.json).

## Lessons that changed the plan

- **Starting p depends on the optimizer/initializer.** Original Adam failed at p=0.055/0.062 in matched n=3/5/7 controls; p=0.02 allowed positive CI. Bee's same-seed lower starts recovered positive CI on 6/6 versus 0/12 near the threshold, but none reached 0.0634.
- **Skip warmup for the n=5 recipe.** Warmup 100/500 and fixed low-p fitting each gave 0/3 strong states, versus 3/3 without warmup. Fine target/window/decay changes mostly retained the same basin. A flat low-CI curve alone was insufficient. Cap=0.01 also did not transfer uniformly: at n=4 it gave 1/3 strong states versus 2/3 for 0.002.
- **More hidden nodes were not a cure.** n=5 Adam nh=3/6/12 gave 8/10, 10/10 and 9/10 strong states; Bee gave 1/5 at each width. n=7 nh=4/8/16 each gave 1/2 at a common 60k calls. Half-width also polished near the record, without a large measured computation saving.
- **Wide parameters often wasted proposals.** 857/1,000 actual ±20 global draws had reference entropy below 0.01 bits. Wider bounds supplied a rare good state, but uniform scouts alone did not solve near-threshold starts. Measure useful correlations, not parameter spread alone.
- **Short Adam finishes mostly improved precision.** n=7 finishes took about 19 seconds/300 updates. The lower parents stayed in lower basins; refinement did not replace discovery.

## Cost, monitoring and files

Budget: 27 Nov 2026, 01:00–09:00 Toronto. Last trial: 08:13:03; remaining time went to verification/reporting. Training clocks sum to 12.44 worker-hours because two workers overlapped. A 4.93-minute queue-review gap is logged. [Hourly checks](hourly_checkins.csv); [integrity/accounting](resources/artifact_audit.json).

With the study's validated local CI evaluator on this 8-core/16-GiB CPU machine, broad tuning is practical through n=7; n=8/9 suit selected runs. n=10 fitted a probe but cost 6.36 seconds/value and about 220 seconds per estimated Bee update with GradPolicy. [RESOURCE_ESTIMATION.md](RESOURCE_ESTIMATION.md) gives the measured table, formulas and portable commands.

Plotting stayed outside training. Full redraws every 100 updates took 14.3 seconds versus 2.65 without plots in the 300-update n=3 benchmark. Every epoch/candidate was saved. Progress plots retain 1e-6 screening brackets; final tables use fine checks.

- Plots: [dashboard](plots/tuning_summary.png), [study timeline](plots/study_progress.png), [Adam training + all gradients](plots/recommended_adam_training.png), [all Bee candidates](plots/best_cold_bee_training.png), [Adam widths](plots/adam_width_screen.png), [n=7 widths](plots/long_width_matched_calls.png).
- Evidence: [EXPERIMENTS.md](EXPERIMENTS.md), [original plan/revisions](PLAN.md), [milestones.csv](milestones.csv), [runs.csv](runs.csv), [comparisons.csv](comparisons.csv), [p_steps.csv](p_steps.csv).
- Reuse: [checkpoints/](checkpoints/), [loading/replay/score definitions](RUNNING.md).
- Other machines: [small code/checkpoint bundle](portable_checks.zip), [commands and scope](PORTABLE_CHECKS.md). It excludes the large histories.

All 610 runs have derived diagnostics; all 141,354 p changes are exported. Full histories occupy 33.1 GiB in trials/. Archive scans were one complete and three partial: no ≥1e-6 improvement found, with unvisited tails untested. Repository changes are confined to tuning_logs; original model/optimizer/README/notebooks are untouched.

## Next tests

[next_experiments.csv](next_experiments.csv) gives proposed comparisons, budgets and decision rules; none is running.

1. At n=7, balance R populations and filter near-pure R candidates in half the scouts, keeping the others raw and compare against raw scouts on 20 paired seeds. Match wall time and count proposal-generation cost as well as CI calls. Target a verified gain beyond 0.063452. Fewer zero-CI proposals without a threshold gain would call for different code correlations, not just larger bounds.
2. Form new states in separate lower-p searches, then test/promote candidates at high p. If staggered starts do not help, change state families before another fine decay grid.
3. If m=2 must use both logical references, specify that constraint and inspect the reference spectrum before further tuning; the current objective permits an effectively unused reference degree of freedom.
