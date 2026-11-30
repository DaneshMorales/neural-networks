# Measured lessons

Entries are chronological, including interim results. Later comparisons update
earlier screens; HANDOVER.md gives the final conclusions and next priorities.

## R00 — Recovery and preflight checks

- Expected: resumed Bees must reproduce uninterrupted weights and continuation.
- Observed: 20 + reload + 20 updates exactly matched 40 uninterrupted updates, including the p schedule (`resources/recovery_check/result.json`).
- Setup faults caught before tuning: gradient probes needed QuCumber parameter gradients enabled; Torch 2.0 required explicit Generator serialization. Both were corrected and the checks rerun. No failed probe is counted as a training result.
- Decision: keep 30-second atomic checkpoints and one supervised retry.

## R01 — Runnable n

- Expected: joint Kraus storage would set the first limit.
- Observed: at m=1, joint n=6 used about 1.27 GiB peak RSS and 0.156 s/value; local evaluation used about 0.26 GiB and 0.00586 s/value. The local path also ran n=9 at about 0.67 GiB and 0.624 s/value. n=10 was skipped by the conservative 2 GiB planning cap.
- Lesson: n=9 fits a single evaluation, but 32 Bee trials already cost about 20 seconds/update before other work. That is too slow for a broad eight-hour search.
- Decision: tune mainly n=1–7; run limited n=8 trials and treat n=9 as a capacity probe unless later evidence justifies more time. m=2 adds density-matrix cost; n=8 was measured at about 0.513 s/value.
- Caution: timings are short probes with concurrent setup work. Confirm whole-trial throughput and retain one Torch thread for now.

## R02 — Plotting cost

- Expected: final-only rendering would preserve training speed.
- Observed: matched 300-update n=3, nh=4 runs produced identical final p/CI. No plotting took 2.65 s on average. CI panels redrawn every 100 took 4.04 s. The full monitor took 14.32 s with those redraws; final-only took 2.78 s training plus 4.70 s to render once. Image export is additional and is excluded from those timings.
- Lesson: even every-100 redraws cost substantially for these small objectives; full monitoring made this case about 5.5 times slower. This ratio will shrink for expensive larger n.
- Decision: save every epoch and every Bee candidate; plot completed runs and occasional batch summaries. Health checks do not render figures.

## E01 — Initial p (running)

- Prediction: p=0.04 or 0.055 may avoid a low-p reserve of CI without losing useful directions.
- Comparison: m=1; n=1,3,5,7; nh=n+1; p=0.02/0.04/0.055; seeds 4101/4102. Same per-n wall budget, Bee settings and GradPolicy. Exact inputs are in `queue.json` and each trial folder.
- First diagnostic: n=1, p_start=0.02, seed=4101 stopped at p=0.054 with CI=0.104 despite a frozen-state threshold near 0.063096. The growth gate can stop continuation once weights settle, even while substantial CI remains. The same seed starting at 0.04 reached p≈0.063096.
- Next test added to E02: compare larger p-step caps and inspect residual CI at stalled stages. If a large reserve still cannot be spent, test an explicitly labelled experimental reserve rule; do not silently change GradPolicy.
- Full comparison and recommendations await the remaining seeds/n.

## R03 — Why low-p CI is a poor ranking target

- Prediction: fixed states can reverse their CI ranking as p increases.
- Observed: in the SAME m=1,n=5 space, one-input Bell CI at p=0.02 is 0.577457 bits versus 0.440070 for five-input repetition. At p=0.0634, Bell CI is −0.003350 while five-input repetition remains +0.000341. The three-input reference is also negative there (−0.000246). All unused inputs are fixed pure states.
- Lesson: optimizing only the larger low-p CI can select a worse threshold. This is a concrete control example; it does not prove that frequent continuation or broad Bees wins every training comparison.
- Next: compare policies by verified threshold AND the CI reserve along continuation. `resources/reference_curves.csv` and `plots/central_observation_controls.png` retain the data and figure.

### E01 first-seed result (second seed still running)

| n; nh | p_start=0.02 | p_start=0.04 | p_start=0.055 | Lesson to check on seed 4102 |
| --- | --- | --- | --- | --- |
| 1; 2 | 0.063096 | 0.063096 | 0.063096 | Same frozen-state threshold, but the low start stalled at much smaller training p. |
| 3; 4 | 0.063373 | 0.063373 | 0.063373 | Starts tie at the current 1e-6 bracket resolution. |
| 5; 6 | 0.063294 | 0.063294 | 0.063366 | A later start found a better basin on this seed. |
| 7; 8 | 0.063076 | 0.063285 | 0.063267 | Intermediate p won; only 184–199 updates fit the budget. |

Values are verified frozen-weight positive-CI lower bounds, rounded to six decimals. Seed=4101 throughout; m=1. n=1 gets 30 seconds, other n get 90 seconds, plus recorded final checkpoint/validation cost. No single start is best at every n. The n=5 lower-start witnesses put >99.6% of probability on two basis strings differing in four input bits. This suggests a four-input structure; it is not proof that the fifth input is completely unused.

### R01 extension — n=10 and worker count

- Prediction after n=9: the conservative memory formula may exclude a runnable case.
- Observed: an isolated n=10, m=1, nh=12 probe passed a 2.5 GiB monitored RSS/100-second guard. Peak RSS was 1.54 GiB; value/weight-gradient/p-gradient costs were 6.36/15.13/16.33 seconds. Only one sample per mode fit the probe's timing rule. Raw record: `resources/n10_controlled_probe.json`.
- Lesson: n=10 is evaluation-feasible but too slow for broad Bees tuning in eight hours. The initial 6.6 GiB analytic guard overestimated this process; retain measured peaks alongside formulas. n=11 remains untested.
- Decision: retain broad n<=7 tuning and limited larger-n follow-ups. Two ordinary trial workers use about 340 MiB each at the observed point, so the supervisor now runs two one-thread workers. It waits for available memory before launching and terminates a worker if sampled RSS exceeds 2 GiB.
- Handover: the old supervisor was paused, its active trial finished normally, then the two-worker supervisor started. No trial was interrupted or retried. `resources/controller_upgrade.json` records the transition.

## Hour 1 health check — 02:00 Toronto

At 07:00:20 UTC, 42 trials had completed. Both workers had recent heartbeats and saved checkpoints; there were no training crashes or retries. Trials that failed to find CI >=1e-7 are scientific failures, not process crashes. The latest batch plot is saved separately as `plots/hour_01_summary.png`.

The n=5 two-seed comparison favors p_start=0.055 so far: both runs succeeded, with thresholds 0.063366 and 0.063371. Starts at 0.060/0.062/0.0630 were less consistent, and 0.0633 found no accepted state on either seed. E02 will therefore use p_start=0.055. n=7 remains a separate choice; its near-start second seed is still finishing.

The fixed-state control also limits a simple slope interpretation: at p=0.02, five-input repetition has a slightly more negative dCI/dp than Bell (−17.217 versus −16.664), but at p=0.055 it falls much more slowly (−7.256 versus −11.773). One low-p slope is not enough to rank eventual thresholds.

## R04 — Can the current RBM represent the missing state?

- Prediction: a constructed repetition-like RBM should beat cold search without adding hidden nodes. This distinguishes search failure from a demonstrated capacity limit.
- Observed: n=5, nh=6, bounds ±10 reached p=0.06345086 with fixed constructed weights; norm, trace, PSD, independent CI and p-gradient checks passed. At p=0.0633 its CI is 0.000988 bits. Cold search has reached 0.063371 so far. n=3/nh=4 and n=7/nh=8 controls reached 0.06337524 and 0.06340980.
- Lesson: this n=5 ansatz already contains a better state. More hidden nodes are not yet a justified remedy for the observed failure to find it. These controls are specified initializations, not optimization discoveries. A weaker control at another width does not prove that width is incapable; extra nodes can also be left unused.
- Next: compare broad Bee settings and cold initialization first, then test structured starts separately. The 44 control settings and saved parameters are in `resources/capacity_controls/`; the three headline checks are under its `validated/` folder.

## E02 — Continuation screen (complete)

- Prediction: reducing the CI reserve should help threshold search, but moving too fast may remove time to form a useful state.
- Observed at n=5, nh=6, p_start=0.055: cap=0.002 gave 0.063366/0.063371 on seeds 4101/4102. Caps 0.01 and 0.05 gave 0.063294/0.063371. Growth windows 1e-6/1e-5/1e-4 and tested target-CI/decay settings have not changed that latter pair at 1e-6 bracket resolution. The reserve rule ties the original policy at each tested cap.
- Warmup: at cap=0.01, medians for 0/25/100 fixed-p warmup updates were 0.063332/0.063328/0.063323. No imposed warmup helped this comparison. The policy already waits for enough positive CI/growth.
- Fixed-p control: holding p=0.02 achieved CI≈0.638, yet the validated final/retained candidates reached only p=0.062720/0.062834. Continuation from the SAME p=0.02 and seeds reached 0.063294/0.063371. Historical candidates still need the archive audit before claiming which method found the best state anywhere along its path. Fixed p=0.06 was stronger, with median 0.063364.
- Lesson: a flat low-CI curve is a diagnostic, not sufficient evidence of the best threshold. The basin selected early matters more than fine decay tuning here.
- Next: carry the robust moderate cap into E03 unless the remaining patience tests improve it. Audit historical candidates to check whether fixed-p training discarded better-threshold states.

E02 completed 42 trials (21 recipes × two seeds) in 33.3 elapsed minutes with two workers. Patience 10/50/200 and decay factors 0.5/0.9/0.98 did not change the cap=0.01 threshold pair at this resolution. E03 keeps the original GradPolicy, cap=0.002, window=1e-5, target=min_ci=1e-6, dynamic decay=0.9 and floor=1e-8. The reserve variant tied it and is kept as an optional remedy for the separately demonstrated high-CI stall.

E09 now audits EVERY recorded initial/update candidate in four matched n=5 histories: fixed p=0.02 and continuation from p=0.02, each on seeds 4101/4102. It starts from the best cold n=5 threshold 0.0633712, raises the screening p by 1e-6 after improvements, and records complete/partial status plus cost. Original endpoint results are retained.

## E09 — Historical-candidate audit

- Prediction: discarded lower-CI states may outlast the final selected state.
- Common-record pass: all 446,420 initial/update candidates in the four matched n=5 histories were visited. Of these, 272,560 were explicitly scored at p=0.0633722; the rest were already below the margin at lower p. None beat the best cold n=5 record by the 1e-6 comparison resolution. All four scans completed; total audit cost was 203 seconds.
- Interpretation: this pass found no hidden state exceeding the continuation record. It does not rule out states better than each fixed-p run’s OWN poorer endpoint. A second pass now checks that separate question, using each endpoint as its starting bound.
- Decision: archive only shortlisted comparisons at this depth; checking every saved candidate is expensive. Keep the original endpoint comparison and archived-state comparison separate.

E09 own-endpoint result: both full scans recovered discarded states. Seed 4101 improved from its endpoint 0.062834 to an archived 0.06312548; seed 4102 from 0.062720 to 0.06313608. These are verified at 1e-8 bracket width. For seed 4101, the winning scout appeared at epoch 1655 with CI=0.46955 at p=0.02, below the endpoint’s CI=0.63806. Thus the fixed-p objective rejected a longer-lived state. The dominant input strings differ in four bits for that scout and three for seed 4102; this is a diagnostic, not a full classification. Neither archive beats the continuation record. E05a will test short Adam polishing from these actual discarded states.

### E05a — Short Adam refinement

- Prediction: polishing the rejected scouts may improve their noise threshold.
- Observed: 1,000 updates took 3.4–4.4 seconds at fixed p and 5.9–6.7 seconds with continuation. At lr=0.03, the two parents reached 0.063298/0.063376. Fixed p=0.063 and continuation tied at the current 1e-6 bracket resolution.
- Lesson: Adam quickly polishes these starts, but this pilot did not bridge the gap to the constructed five-input control at 0.063451. Late fixed-p refinement may be cheaper than carrying continuation through every polishing update.
- Next: measure shorter prefixes and compare the same refinement from stronger Bee results; broader initial states are still needed.

Score clarification from the saved-state curves: for seed 4101 at fixed p=0.02, the CI-selected incumbent crosses the accepted margin at p=0.061909. The reported 0.062834 was the best of the final retained candidates, and the archived scout reaches 0.063125. These are three distinct selected states. The earlier shorthand “endpoint” referred to the reported retained-candidate pool; RUNNING.md now defines each field explicitly.

## Hour 2 health check — 03:00 Toronto

At 08:00:20 UTC, 124 optimizer trials had completed. Both workers were progressing, checkpoints were recent, and no training crash or retry had occurred. The eight Adam pilot trials finished successfully; the breadth screen resumed. A positive-CI failure in a late-start trial is still recorded separately from a process failure.

### E03 new best — bounds ±20

With n=5/nh=6/p_start=0.055, seed 4102 reached a freshly verified p=0.0634486520 (CI=1.0272e-7). Original joint Kraus and local CI agree within 5e-16 bits; norm/trace/PSD and finite-difference p-gradient checks passed. The derivative is −6.55095. This is a cold-search result, separate from the constructed control at 0.0634508622.

Seed 4101 with the same bounds reached 0.063296, so this is currently a strong best state with high variability, not a robust per-run recommendation. New independent seeds, nearby bound ranges and short Adam polishing now take priority before the breadth grid resumes.

## E06a/E03b — Does the wider-bound result repeat?

The new ±20 seeds 5101/5102/5103 reached 0.063375/0.063373/0.063375; none reached 0.0634. Across the five tested seeds, ±20 has one such success. Bounds ±25 matched ±20 on the original two seeds within the 1e-6 screen resolution; ±15 did not reproduce the high result. The saved ±20 state remains valid, but these data do not support calling it a reliably high-threshold single-run recipe. Keep multiple starts and preserve the best state. The initial-p interaction screen now checks whether a later start changes that hit rate.

A prepared width grid remained held during review, causing a 4.93-minute interval without active workers (08:23:49–08:28:45 UTC). It is released and queued; no trial crashed or lost state. `resources/queue_review_gap.json` records the interval. This time remains part of the eight-hour budget.

## E05b — How much Adam polishing is enough?

The ±20 cold Bee state starts at p=0.063448652. At fixed p=0.0634, lr=0.03 reaches a frozen threshold of 0.063451946 after 300 updates (1.05 seconds); 1,000 updates give 0.063451951 (3.52 seconds). That later gain is below the 1e-8 validation resolution. Use a few hundred updates for this polishing case, then spend further time on exploration. The full prefix table is `refinement_prefixes.csv`.

## R06 — Verified transfers for larger problems

A smaller RBM can be copied into larger n/nh, or into larger m, with added independent |+> qubits and zero hidden rows. Transfers from the learned n=5/nh=6 state to n=7/nh=8, n=8/nh=9, and m=2/n=5/nh=7 preserved CI within 5.8e-15 bits and dCI/dp within 1.4e-14. State fidelity was one to rounding precision. This supplies a valid starting lower bound at larger sizes; it does not show that the extra qubits were used or that a new larger code was discovered. Any later jitter changes that exact starting state and is logged separately.

## E06b — Late-start failure is not universal

At n=5/nh=6 with ±20 bounds, seeds 5101/5102 succeeded even from p=0.0633 (thresholds 0.063373/0.063376). The earlier ±10 screen failed on seeds 4101/4102 at that start. Both the bounds and the seeds changed, so this is not yet an isolated bound effect. Starts 0.060/0.062/0.0630 with ±20 also reached about 0.06337, but none of these eight runs reached 0.0634. Thus “never start at 0.0633” would be too broad a rule: the outcome can vary across these settings and seeds. A later start alone did not improve the high-threshold hit rate in this pair. Keep p=0.055 as a working broad-search start until the width comparison changes it. E06c adds the four missing matched-seed trials to separate the bound change from the seed change.

The winning ±20 run stayed near p=0.063375 until a new global scout at epoch 2283 supplied a better basin (CI=0.0001366 at p=0.0633751). Its two dominant input strings differed in all five bits. Local foragers then raised p through 0.0634 and toward 0.063448. This is a concrete late exploration success, rather than only further polishing of the old site. A flat incumbent curve alone would have stopped the run before it happened. `plots/best_cold_bee_training.png` displays every recorded candidate (106,245 including initialization), retained-site histories, and the actual continuation schedule; no sampling is used.

## Hour 3 health check — 04:00 Toronto

At 2026-11-27T09:00:21.431949+00:00, 198 trials had completed, with 0 process failures and 0 retries. Both workers were active and their checkpoint/heartbeat ages were recent. Cold n=6 now has an independently verified p=0.063449521 state (nh=7, ±20, seed 4102); the matched seed reached 0.063375. Width testing continues before the high-p discovery, transfer, cold Adam and m=2 groups. The plot snapshot is `plots/hour_03_summary.png`.

## E05c pilot — Cold Adam depends on initialization

At n=5/nh=6/p_start=0.055, lr=0.01/0.03 and seeds 4101/4102, all four 90-second runs completed about 14,000 updates without an accepted positive-CI state. CI approached zero from below and p never advanced. Initial reference entropy was 0.0251 bits on seed 4101; it fell to 9.33e-10 bits in that lr=0.01 run. This supports the near-product-basin diagnosis, rather than a claim that Adam is universally unsuitable. E11 replaces less informative learning-rate arms with wider random initial weights; no source optimizer behavior is changed.

E04 n=5 interim result: nh=3 gave p=0.0632909/0.0633733; nh=6 gave 0.0632964/0.0634481; nh=12 gave 0.0633739/0.0634495, all at ±20 on seeds 4101/4102. A larger width improved this pair, but the high-threshold hits share seed 4102 and are not independent repeats. E06d supplies the missing matched wider/narrower results for three further screening seeds.

## R07 — Biased reference amplitudes

Across 11 probabilities q from 0.5 to 1e-4 at n=3/5/7, the balanced repetition state had the highest tested threshold in all three cases. For n=5, q=0.5 gave p=0.0634520102, versus 0.0617578250 at q=0.1. This 2.88-second fixed-state check supplies no reason to prioritize amplitude bias within this family; it is not a statement about arbitrary RBM states. Independent local Kraus agrees. The balanced n=3/5/7 reference brackets are now refined to 1e-8; the original 1e-7 table is retained as reference_states_original.csv.

## E13 — First fresh-seed Adam check

With n=5/nh=6, p_start=0.02, lr=0.03, std=0.3 and 2,000 updates, four of five fresh seeds (7102–7105) reached ≥0.06345; seed 7101 reached 0.063297. Each took about 12.6–12.9 seconds. This is much more promising per unit time than the current cold Bee recipe, but is not a guaranteed per-start result. Default-initialization controls at the same lower p are now running; the two original zero-jitter/lr=0.01 seeds also reached ≥0.06345, so the earlier improvement cannot be attributed to added noise alone. Keep continuation, initial p and initialization as separate factors in the next comparison.

Plot correction before hour 4: the summary CI-versus-p panel now includes the pre-change CI that triggered each continuation step, at its previous p. Its earlier CSV-only aggregation retained post-change scores and later scores at each p, but could omit that triggering peak. Raw pre-change scores, full optimizer histories and the all-candidate training figure already contained the values. The corrected dashboard should be used to judge accumulated CI and curve flatness. Negative stage peaks now use x markers.

## Hour 4 health check — 05:00 Toronto

At 2026-11-27T10:00:19.632084+00:00, 322 trials were complete, with 0 process failures and 0 retries. Both workers were progressing with recent heartbeats/checkpoints. Width testing is complete; E11 initialization and E14 Adam continuation tests are next before matched Bee repeats, larger-n transfers and m=2. The fresh n=5 default/std0.3 lr=0.03 recipes each reached ≥0.06345 on four of five seeds, with complementary misses. n=7 cold Bee nh=16 independently reached 0.063450379; short Adam refinement of the best cold states at n=5/6/7 produces ≥0.06345. See plots/hour_04_summary.png and resources/hour_04_status.json.

## E11 — Initialization scale screen complete

At n=5/nh=6, all 20 runs starting at p=0.02 found positive training CI; only four reached p≥0.0634: std=0.3/lr=0.01 (one seed), std=0.3/lr=0.03 (both), and std=1/lr=0.03 (one). No std=2/4/8 run reached that threshold. At p=0.055, std=0.3 failed on both seeds; std=1/2/4/8 each succeeded in positive training CI on only one seed per learning rate, with no ≥0.0634 states. All 20 p=0.062 runs failed to obtain positive training CI. Thus simply increasing random weight scale is not a substitute for an appropriate p start; the small std=0.3 option remains useful as one alternative, not a universal initializer. Some failed training runs retain weak states valid only at much lower p; comparisons.csv now separates those from positive training at the requested noise.

## E14 — Adam continuation controls

At n=5/nh=6, p_start=0.02, lr=0.03, 2,000 updates and seeds 8101–8103, immediate continuation with cap=0.002 reached ≥0.0634 on 3/3 default starts. Caps 0.01/0.05 also gave 3/3, whereas cap=0.0001 gave 0/3 (median threshold 0.063053). Warmup25 retained 3/3 but slightly poorer finite-update thresholds; warmup100 and warmup500 each gave 0/3 (medians 0.063095 and 0.062838). Fixed p=0.02 gave 0/3, median 0.062838. Targets 1e-7–1e-4 and growth windows 1e-6–1e-4 did not change the successful default-start basin in this three-seed screen.

For std=0.3, cap=0.002 gave 2/3 and cap=0.01 gave 3/3; cap=0.0001, warmup100 and fixed p all gave 0/3. Carry cap=0.01 into E15's untouched five-seed check, retaining cap=0.002 as its control. Do not generalize the cap to other n before E16. No imposed warmup is the working choice.

E09b scanned all 18,009 recorded current/initial Adam vectors in the nine default-start warmup100/warmup500/fixed-p histories. No vector improved its own reported final threshold by 1e-6. All scans completed; cost 17.1 seconds. This differs from the earlier Bee scout audit: these Adam controls supply no evidence that a five-input-level state was found and then discarded. The benefit of continuation here is a changed trajectory through weight space.

E05d finishing generalized across n=1–7. At lr=0.03, 300 fixed-p updates took 0.29/0.35/0.44/0.55/1.00/3.21/17.32 seconds for n=1 through 7. Fresh 1e-8 brackets give p=0.063096532, 0.063096532, 0.063376629, 0.063376431, 0.063451999, 0.063451940 and 0.063452005. All independent CI, physical-state and p-gradient checks passed. The two learning rates share one best cold Bee parent per n and are not independent discoveries. The larger-n cost is explicit; a “few hundred updates” does not have one fixed wall time.

## E15 — Held-out n=5 result

On seeds 9101–9105, default initialization reached ≥0.0634 on 5/5 with both caps 0.002 and 0.01. Added std=0.3 reached 5/5 with cap=0.002, but only 3/5 with cap=0.01. Thus the small screen's cap improvement did not transfer uniformly to the perturbed initializer. With default initialization, cap=0.01 lowered median peak CI to 0.00516 from 0.01635 bits; median time to positive CI at p≥0.0634 was 0.606 versus 0.738 seconds. Full 2,000-update training still took about 13 seconds. Keep default cap=0.01 and perturbed cap=0.002 as separate recipes; E17 supplies ten new seeds before the final recommendation. Exact per-run timing and outcomes are in heldout_adam_results.csv.

## E16 — The n=5 cap choice does not transfer uniformly

Same default start, p=0.02, lr=0.03 and seeds 9201–9203, 2,000 updates.

| n | Cap 0.002: threshold range | Cap 0.01: threshold range |
| --- | --- | --- |
| 2 | 0.06283836–0.06284042 | 0.06284042–0.06284042 |
| 4 | 0.06329773–0.06337601 | 0.06329773–0.06337601 |
| 6 | 0.06336090–0.06345085 | 0.06336159–0.06345154 |
| 7 | 0.06329704–0.06340965 | 0.06329704–0.06340965 |

At n=2 neither cap found the stronger ≈0.063096 state. At n=4, cap=0.002 reached the ≈0.063376 family on 2/3 seeds, versus 1/3 with cap=0.01. At n=6 both reached ≥0.0634 on 1/3. At n=7 neither reached the best saved ≈0.063452 level: two seeds approached ≈0.063410 and one stayed near ≈0.063298. Thus keep the n=5 recommendation local to n=5; changing the cap alone does not replace broader exploration or a better starting state at larger n.

## E17 — Ten further n=5 seeds

On untouched seeds 10001–10010, default initialization reached ≥0.06345 on 10/10 with both caps 0.002 and 0.01; std=0.3 with cap=0.002 gave 7/10. Combined with E15, the two default recipes each have 15/15 successes on the same confirmation seeds. These data support either cap; they do not establish a hit-rate advantage for 0.01. Prefer default initialization/cap=0.01 provisionally for its smaller early CI hump; keep the original cap as a comparable control. The added-noise branch is a fallback that rescued some earlier seeds, not the preferred default.

## E19 — A faster screen trades a little final precision

The E17 default/cap=0.01 histories reached p≥0.0634 on 8/10 seeds after 100 updates and 10/10 after 300. Taking every 300-update snapshot and applying a new Adam instance for 300 fixed-p updates at p=0.0634 kept 10/10 successes. Estimated combined training time was 3.89 seconds, versus about 13 for 2,000 continuation updates; startup/validation are separate. Fine brackets for the shorter route were 0.06345043–0.06345150, trailing the same seeds’ 2,000-update states by 0.16–0.95e-6. Use it for cheap screening, then polish finalists; keep the longer route when maximizing the final threshold. Full paired data are in short_pipeline_results.csv.

## E06c — Matched late-start bound comparison

At n=5/nh=6/p_start=0.0633, radius=1, matched seeds 4101/4102/5101/5102 gave positive training CI on 1/4 with ±10 bounds and 3/4 with ±20. Only ±20 reached ≥0.0634 (seed 4102). This supports a bound effect in this small paired comparison and resolves the earlier seed/bound confound. It still does not establish a universal best initial p; the direct-high-p group tests that separate question next.

E05e's extra 1,000 fixed-p updates took 2.05 seconds at n=4 and 12.12 at n=6. Fine checks improved their states to p=0.06337658 and 0.06345201. This closes small remaining gaps in already successful states; it does not change the exploration lesson.

## Hour 5 health check — 06:00 Toronto

At 2026-11-27T11:00:22.988075+00:00, 506 trials had completed, with 0 process failures and 0 retries. Both workers and checkpoints were current. Direct near-threshold Bee searches are running; larger-n transfers and m=2 follow. The longer n=7 group now compares nh=8/16 at matched 100,000-call ceilings on two seeds. Two originally planned warm long trials were replaced before launch; warm transfer remains tested in E07. Snapshot files: plots/hour_05_summary.png, hour_05_study_progress.png and hour_05_width_screen.png.

## R08 — Why a very late cold start can reject a useful seed

The actual winning scout at E03 epoch 2283 had a frozen threshold of 0.06339583. Its CI was +0.0001042 at p=0.06338, but −0.00002725 at p=0.0634. Eighteen later Bee updates raised that lineage’s threshold to 0.06344062. The saved Bee winner reached 0.06344865, and 300 Adam updates reached 0.06345195. Starting at 0.0634 would reject this raw scout, although local work made it useful beyond 0.0634. Its cached source score was reproduced before these evaluations.

This is a post-hoc explanation of one observed route. It supports raising p while states form; starting as close as possible to the final threshold is not always helpful. A trained warm start already has positive CI there. Fixed-weight curves and exact vectors are in `plots/scout_formation.png` and `resources/scout_formation/`.

## E06d/E05f/E05g — More hidden nodes did not improve the n=5 hit rate

At n=5, p_start=0.055, bounds ±20 and radius 1, nh=3/6/12 each found a state above p=0.0634 once in the same five seeds (4101/4102/5101/5102/5103). The half-width hit was seed 5101; the other widths hit on seed 4102. Larger widths have no demonstrated hit-rate advantage here.

The nh=3 state improved from 0.06344398 to 0.06344959 with 300 fixed-p Adam updates, then to 0.06345153 with a further 1,000 updates in a fresh Adam instance. These stages took 1.53 and 4.09 seconds. Thus most of its gap was local refinement; the remaining difference from the strongest wider state is about 0.5e-6. This does not establish the smallest sufficient width. `width_all_seeds.csv` distinguishes the original and added seed tests.

## R09 — Wide parameters mostly produced nearly pure reference states

From E10’s n=5/nh=6/p=0.0634 all-global run, 1,000 evenly spaced actual ±20 candidates had median reference entropy 2.0e-8 bits; 857 had S(R)<0.01 bits and 413 had |CI|<1e-10. Scaling the SAME vectors to ±10 gave median S(R)=0.000358, with 672 below 0.01 bits and 53 near-zero CI values. Neither sample contained CI≥1e-7 at that p. Five cached source scores were reproduced exactly; analysis cost was 2.70 seconds.

Thus large parameter spread is often spent on almost uncorrelated reference states in this proposal distribution. This does not make ±10 the better optimizer: ±20 supplied rarer, sharper successful states in earlier training. Next test proposals that preserve useful reference correlations, and count their generation/filtering cost. Merely increasing the number of uniform scouts is not the only way to broaden the search. Exact sample rules and values are in resources/proposal_diagnostics.json/csv.

## E10 — Starting directly near the threshold failed this screen

At n=5/nh=6, bounds ±20, p_start=0.06338/0.0634, balanced Bee and all-global sampling each failed to obtain CI≥1e-7 on all three seeds 6101–6103. Every trial completed its 180-second budget; there were no process failures. Together they made 2,456,613 training objective calls. Physically valid weak states at much lower p are not successes at these starts.

More uniform global calls did not solve this near-threshold cold-start problem. Combined with R08/R09, this favors starting below the final threshold or using a trained warm state, then testing proposals that preserve useful reference correlations. The comparison does not prove lower-p training would succeed on the same three seeds; that matched lower-p control was not run.

## E07 — Larger models retain a learned smaller code; cost rises quickly

Transfers of the learned n=5 state into m=1/n=7/8/9 retained a finely checked threshold of 0.06345195. The added inputs began in pure product factors; this is transferred performance, not discovery of a better larger code. Fixed-p Adam used 300 updates in about 19 seconds at n=7 and 113–114 at n=8. At n=9 the 300-second cap allowed only 121 updates on the first seed. Whole-update costs are in resources/optimizer_update_measurements.csv.

Warm Bee continuation advanced p from 0.0634 to about 0.0634518 using the reserve rule, with CI near 1e-6. The m=2/n=5 transfer also retained 0.06345195, but S(R)=0.999999 bits and only 3.8e-12 probability lay beyond its largest two reference eigenvalues. It effectively uses one reference degree of freedom; it is not a demonstrated two-logical-qubit gain. Cold m=2 comparisons follow.

The two 300-second cold n=8 pilots reached 0.06324005 in 80 updates, 0.06336090 in 83 updates. Their much smaller call budgets do not establish a capacity limit; the warm transfer already supplies the stronger lower bound.


## E05c — Original Adam starts need lower p

The completed matched lr=0.01 controls use seeds 4101/4102 and nh=n+1. At n=3, p_start=0.02 reached 0.063376 on both seeds in 5,000 updates; starting at 0.055 or 0.062 produced no CI≥1e-7 on either seed. At n=5, the same pattern held: p_start=0.02 reached 0.0634515 on both seeds, while both later starts failed after roughly 14,000 updates. At n=7, the 30-second pilot allowed only 212–216 low-p updates and reached 0.0634028/0.0632318; neither later start had positive training CI in its 261–266 updates.

Thus use p_start=0.02 for the original Adam initializer. Bee's useful p_start=0.055 at n=5 does not transfer to cold Adam. The longer fresh-seed Adam comparisons, rather than these two old seeds, determine the n=5 recipe. n=7's short control is evidence about initialization under that budget, not a converged threshold or a matched comparison with its longer Bee runs.


## E08/E18 — Cold m=2 models mostly use one reference degree of freedom

Bee used n=3/5, nh=n+2, p_start=0.04/0.055/0.062 and seeds 5101/5102. All six n=3 runs reached about 0.063376; all six n=5 runs stayed between 0.063368 and 0.063377. Adam used p_start=0.02, lr=0.03, 2,000 updates and seeds 9401–9403. At n=3, caps 0.002/0.01 reached the three-input-level threshold on 3/3 and 2/3; at n=5 both caps reached ≥0.0634 on 2/3, with the same seed 9403 miss. Successful n=5 Adam states checked at 0.06345124–0.06345170 in about 40 seconds per trial.

All 24 saved states passed physical, independent-CI and gradient checks. Reference entropy was 0.99937–1.00004 bits; at most 1.72e-6 probability lay beyond the largest two reference eigenvalues. Thus increasing m to 2 did not demonstrate useful use of two logical qubits or a better threshold in this screen. This is a property of the trained states, not a limit on m=2. Keep the reference-spectrum check in future m=2 experiments. Two short fixed-p finishes now test whether the small remaining gaps are local refinement.


## Hour 6 health check — 07:00 Toronto

At 12:00:18 UTC, 567 trials were complete, with no tuning-process failures or recoveries. The independent review found fresh worker heartbeats and checkpoints. All 24 cold m=2 states are checked; the long n=7/nh=16 pair is active. Seed 9102 first visited p≥0.0634 with positive CI at epoch 715, 385.6 seconds and 23,720 calls, beyond the earlier three-minute budget. Its matched nh=8 trial is still queued, so this is not yet a width conclusion. Hour snapshots are plots/hour_06_summary.png and hour_06_study_progress.png.


## E12 first pair — Longer search helped one n=7 seed

At nh=16, seeds 9101/9102 completed 100,028/100,025 objective calls in 26.56/26.66 minutes. Their original 1e-6 sweep brackets were 0.06337601/0.06345085; rechecking the same final candidate pools at 1e-8 gives 0.063376586/0.063451265. All independent checks passed. The latter seed first visited positive CI at p≥0.0634 after 6.4 minutes, beyond the short pilot budget. More time can therefore matter on this trajectory, but the other seed still found the lower basin. The matched nh=8 pair is running; no width conclusion yet.

The finer pool check resolves ties within the sweep's retained candidates. It adds no optimization and is separate from scanning all historical candidates. Original trial scores and weights are preserved.


## E09c — First long-history archive checks

For n=7/nh=16, seed 9101's full 96,869-candidate scan found no state beating its reported bound by 1e-6. It needed 8,518 new CI calls after 88,351 safe lower-p exclusions and took 154.5 seconds. Seed 9102's 180-second limit covered 44,492 of 96,837 candidates, with 9,796 new CI calls and no improvement found. That second result is partial. Finer improvements within 1e-6 and the unvisited tail remain outside this audit's claim. The original retained-pool fine checks are separate and complete.


## E12 — Matched 100k-call n=7 comparison complete

All four cold runs reached their call ceilings (100,022–100,028 calls). Fine retained-pool brackets:

| nh | Seed 9101 | Seed 9102 | Runs ≥0.0634 |
| --- | --- | --- | --- |
| 8 | 0.063451543 | 0.063376404 | 1/2 |
| 16 | 0.063376586 | 0.063451265 | 1/2 |

The stronger states first crossed positive training CI at p≥0.0634 after 6.3/6.4 minutes, beyond the earlier three-minute screen. More time helped form a strong state on those trajectories; doubling hidden nodes did not improve this two-seed hit rate. Both widths' portfolio covers the two seeds at twice the cost, which does not establish a per-call advantage. nh=8 took 27.74–27.77 minutes and nh=16 took 26.56–26.66; concurrent archive analysis during nh=8 makes a width-speed interpretation inappropriate. Four short fixed-p finishes are queued for ALL parents, including the lower basins. E22 tests half-width at matched call prefixes next.

## E21 — The n=5 Adam width choice differs from Bee

Default initialization, p_start=0.02, lr=0.03, cap=0.01, 2,000 updates; seeds 10001–10010. nh=6 reuses the exact E17 controls; the other widths are 20 new trials.

| nh | Runs ≥0.0634 | Successful fine-threshold range | Median training seconds |
| --- | --- | --- | --- |
| 3 | 8/10 | 0.06345042–0.06345136 | 13.05 |
| 6 | 10/10 | 0.06345094–0.06345166 | 13.05 |
| 12 | 9/10 | 0.06345151–0.06345182 | 12.27 |

Half-width missed seeds 10006/10007; double-width missed 10009. More hidden nodes refined successful states slightly further but did not improve reliability in this paired set. The half-width saved parameters, not measured training time. Timing batches differ, so the 0.8-second median difference is not an isolated width-speed measurement. Keep nh=6 as the working default: it also has the separate five-seed E15 confirmation. The earlier Bee result—one high hit in five at each n=5 width—must not choose Adam's width. See adam_width_results.csv and plots/adam_width_screen.png. All 30 compared pools passed fine CI/physical/gradient checks.

## E05h — Short m=2 finishes

A fresh 300-update fixed-p Adam finish (lr=0.03, p=parent threshold−5e-5) raised the best cold n=3/5 states to 0.063376592/0.063451914. Training took 0.59/3.03 seconds. Independent CI, physical-state and p-gradient checks passed. This improves local precision; it adds no demonstrated second-reference coding gain.


## E20 — Matched lower starts recover positive CI, not the strongest basin

On the SAME seeds 6101–6103, n=5/nh=6/±20/radius=1, both balanced Bee and all-global sampling obtained positive training CI on 3/3 starts at p=0.055. Each of their p=0.06338 and p=0.0634 controls had 0/3. Every arm used a 180-second ceiling. Lower-start frozen thresholds were 0.06337189–0.06337532 for balanced search and 0.06336090–0.06337463 for all-global; none reached 0.0634.

This closes the earlier seed confound: the starting noise caused the positive-training failure in these comparisons. It does not make low-p fitting the threshold objective or show that all-global sampling forms new states. Lower p permits useful selection and, with local recruits, subsequent refinement; it does not solve the weak proposal coverage. Keep p below the final threshold while states form, then continue; next change the proposal distribution or use staggered starting p values across independent searches. Exact 18-run data are in matched_initial_p_results.csv.


## Hour 7 health check — 08:00 Toronto

At 13:00:19 UTC, 606 runs were complete: 603 optimization trials and three zero-learning-rate transfer checks. There were no tuning-process failures or recoveries. Both final n=7/nh=4 workers had fresh heartbeats/checkpoints; one had reached p≈0.063449. The unchanged 08:15 training cutoff reserves 45 minutes for final checks and handover. See resources/hour_07_status.json and plots/hour_07_summary.png.


## E22/E05i/E05j — Half-width also reaches the current n=7 threshold level

The nh=4 pair completed 60,023/60,008 calls in 16.29/16.22 minutes, before the cutoff. At the common 60,000-call point, freshly checked post-update incumbents gave:

| nh | Seed 9101 | Seed 9102 | Incumbents ≥0.0634 |
| --- | --- | --- | --- |
| 4 | 0.063373320 | 0.063449489 | 1/2 |
| 8 | 0.063451527 | 0.063376404 | 1/2 |
| 16 | 0.063376586 | 0.063451248 | 1/2 |

This excludes the wider runs' later 100k-call progress. It tests actual incumbents, not every historical candidate. All six prefixes passed the independent checks. No width has a hit-rate advantage in these two paired seeds; more hidden nodes are not required to reach the stronger basin. See long_width_matched_calls.csv and plots/long_width_matched_calls.png.

All six final parents then received 300 fresh fixed-p Adam updates. nh=4's stronger state reached 0.063451957; nh=8 reached 0.063452010; nh=16 reached 0.063451388. Lower parents stayed near the three-input-level threshold. The finishes took 18.25–19.06 seconds each and mostly improved precision, without changing which seeds reached ≥0.0634. The wider parents had 100k calls before finishing, versus 60k for nh=4, so these post-finish maxima are not a matched-call width ranking. All checks passed. long_refinement_results.csv names the exact original parent witness used; the fine retained-pool alternative was not substituted silently.

E05j was scheduled with 156 seconds left before the cutoff and completed both 300-update finishes. All 610 enabled runs finished; 32 disabled planned arms remain explicitly untested. The controller was stopped cleanly after completion, with zero tuning-process failures/recoveries. Training ended before the reserved reporting phase.

## E07b — Updated transfers and no-learning verification

The strongest later saved parents were transferred to m=1/n=8,9 and m=2/n=5. A single lr=0 step through the existing driver left every weight bit-for-bit unchanged; initial, final and saved-witness vectors agree. Fresh fine checks give 0.063452010 at n=8/9 and 0.063451999 at m=2/n=5. They are updated lower bounds from smaller learned states, not new larger codes or independent optimization successes. These three checks are separated from the 607 optimization trials. See resources/final_transfer_checks.json.


## E09c final coverage — One complete and three partial long-history scans

Across the four E12 histories, 251,554 of 387,252 recorded candidates were visited; 42,614 needed new CI evaluations after safe lower-p exclusions. The nh=16/seed9101 scan was complete. The other three reached their 180-second limits. No scan found a state beating its own reported bound by 1e-6. This is not an exhaustive claim about the unvisited tails or smaller improvements. Exact per-run coverage is in long_archive_audit_results.csv.

Final derived tables cover all 610 runs, including 141,354 accepted p changes with their original derivatives, predictions and actual CI. Table IDs and p-step arithmetic passed the coverage check in resources/analysis_coverage.json. Raw binary histories and epoch CSVs are unchanged.


## Final numerical and portability checks

All 125 selected saved-state checks passed. Maximum independent CI discrepancy was 4.09e-14 bits (joint comparison); maximum p-gradient finite-difference error was 3.68e-9. No negative post-change CI was observed across the 141,354 accepted p changes; that is an observation for these policies/runs, not a guarantee for other settings. resources/final_numerical_checks.json holds the physical-state checks.

A clean copy, with the original repository removed from the import path, reproduced the n=5/n=9 exports and their derivative checks. portable_checks.zip contains the frozen code, all 11 exported m/n states and estimation/recheck scripts; it excludes full histories. The bundle CRC, every manifest hash and all local Markdown links passed. See PORTABLE_CHECKS.md and resources/portable_recheck.json.


## Final coarse-tie closure

Rechecked 97 additional retained pools whose coarse upper brackets could improve their m/n record by more than1e-8. All finished and passed independent checks; the threshold records were unchanged. There are now 222 checked saved-state artifacts (including alternative selections from the same trial), not 222 independent discoveries. No record-capable retained pool remains unresolved at this precision. Earlier 125-check counts were interim. Raw-history archive coverage remains partial as stated above. The [shortlist](resources/final_tie_shortlist.json), [smaller group](resources/final_ties_smaller.json) and [larger group](resources/final_ties_larger.json) record every selected pool and its result.
