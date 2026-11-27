# Initial experiment plan

This preserves the original questions and subsequent revisions. HANDOVER.md
gives the final status and the next tests to prioritize.

| ID | Question and comparison | Expected behavior | If seen | If absent |
| --- | --- | --- | --- | --- |
| R01 | Measure current and equivalent local channel cost across n; m=1 first, selected m=2. | Explicit joint Kraus storage becomes the first memory limit. | Use only a validated equivalent evaluator for larger n; report both limits. | Locate the measured bottleneck before setting budgets. |
| R02 | Same training with no plot, redraw every 100 epochs, and one final plot. | Frequent rendering costs time; final plotting should preserve throughput. | Use sparse lightweight health summaries and final plots. | Keep periodic plots if their measured overhead is small. |
| E01 | Initial p: 0.02, 0.04, 0.055 at representative n with fixed settings. | Intermediate starts may avoid long low-p humps without losing a useful direction. | Narrow p starts separately for each n. | Extend lower/higher starts; inspect recovery and gradient signs. |
| E02 | Growth windows/targets/max-step caps, including dynamic versus fixed decay. | Low residual CI and sufficient p steps should reduce the hump and terminal collapse. | Repeat the useful cadence with broad Bees. | Separate a clipped step cap from missing growth or an unhelpful basin. |
| E03 | Broad versus concentrated Bees at matched cost: radius, scouts, sites and recruitment. | Broader search should sometimes keep a better-threshold basin alive despite lower early CI. | Spend more calls on the effective breadth mechanism. | Try narrower local steps and quantify successful global samples. |
| E04 | Hidden widths: about nv/2, nv, 2*nv and nh=12. | Extra nodes may help larger n but may also make simultaneous-coordinate Bee moves ineffective. | Use the best cost/capacity tradeoff per n. | Keep the smaller width and redirect the budget to exploration. |
| E05 | Same checkpoint: continue Bees, short fixed-p Adam, or Adam with continuation. | Refinement may improve the witness if it is not used to accumulate an early CI hump. | Keep only gains that survive re-evaluation and their added cost. | Move refinement later, shorten it, or drop it. |
| E06 | Repeat finalists across seeds and n; add m=2 at selected n. | Gains may depend on n; one lucky seed should not determine the recommendation. | Report median, range, success rate and actual cost. | Retest the mechanism before claiming transfer. |

Order can change after each measured lesson. New tests get an ID and a reason
before they run; unfinished tests stay explicitly pending.

## Added after the first measurements

**E02a — High-CI stall diagnostic.** At n=1, nh=2, p_start=0.02 and seed 4101, compare max_step=0.0001/0.002/0.01/0.05 and the study-only reserve rule with caps 0.002/0.01. Each gets 20 seconds. Prediction: larger caps reduce residual CI, but only spending an existing reserve guarantees that zero further weight growth does not block progress. If the original policy advances equally well, keep its simpler contract. Compare actual final p and remaining CI as well as the frozen-weight threshold. This runs between E01's two seeds; E01 settings remain unchanged.

**E02 — Continuation screen at n=5, nh=6.** Initial p=0.055 is provisional from seed 4101; check E01 seed 4102 before this batch launches. Two seeds, 90 seconds each. Compare caps 1e-4/0.002/0.01/0.05; growth windows 1e-6/1e-5/1e-4; target CI 1e-7/1e-6/1e-5/1e-4; dynamic/fixed/no decay; the labelled reserve rule; and 25/100-update warmups. Change one setting against the specified cap=0.01 reference where applicable. Two fixed-p controls (0.02 and 0.06) test whether continuation improves threshold over maximizing CI at one p. Full dictionaries, including min_ci, are in queue.json.

Expected: faster p advance reduces the large-CI reserve; a larger target may improve search stability but risk selecting the wrong basin. Dynamic decay should affect late waiting rather than the first jump. Warmup may help discover a code or may encourage the low-p winner. If thresholds tie, choose by repeatability, cost and reserve rather than calling a sub-resolution difference a gain. Inspect whole curves before carrying settings to n=7.

**E01b — Starts near the threshold.** The first E01 seed did not support one universal p start. Before choosing E02's initial p, add p=0.060/0.062/0.0630/0.0633 at n=5,7, and p=0.0630/0.0633 at n=3. Same nh=n+1, two seeds and 90-second budget. Prediction: very late starts may help select surviving states but can get stuck near zero CI before discovering a code. Count positive-state successes and compare medians, not just the single best run. If late starts fail, retain a lower start or test a short warmup. E02 waits for this decision.

**E09 — Archive audit (later).** A lower-CI historical member may have a higher frozen-weight threshold than the incumbent. Re-evaluate a stated sample of historical retained sites/candidates at the current best p, bracketing only those that improve it. A gain would justify preserving more historical diversity; no gain would show that lower CI alone did not identify a better state. Keep this distinct from the optimizer's own selection.

E02 also compares window_decay=0.5/0.9/0.98 and initial decay_patience=10/50/200. If these change waiting but not the threshold basin, stop tuning decay finely and spend that budget on breadth and architecture.

E02 start decision after both n=5 seeds: use p=0.055. Run seed pairs together by variant. Hold min_growth_threshold=1e-8 across all GradPolicy arms, so changing the initial growth window does not also change its floor. Target-CI arms keep growth_threshold=1e-5 and move min_ci together with target_ci; later interaction tests may combine settings.

**E03 — Bee breadth screen.** Twenty-two recipes, two paired seeds, n=5/nh=6/p_start=0.055, 90 seconds per trial. Compare concentrated/5-site/6-site/8-site/scout-heavy/local-only/global-only allocation; radii 0.1/0.25/0.5/1/2/4; bounds ±3/±5/±10/±20 at fixed absolute radius 1; initial spreads 0.25/0.5/1.5/3; shrink factors 0.05/0.1/0.2; stagnation limits 10/20/50. Every recipe evaluates 32 candidates/update; total calls can differ through p rescoring. Exact rows are in bee_screen.csv.

Prediction: useful broad coverage may improve the threshold even with smaller early CI. Raw parameter variance alone is insufficient: also count updates with positive-CI scouts, successful local trials and restarts. If wider bounds/scouting only produce near-zero CI, reduce that wasted volume or change initialization. If small radii polish the same basin without reaching the constructed control, test width and structured starting families next. Recheck useful settings at n=7 with its better start p=0.062 and a longer budget.

**E05a — Immediate scout-refinement pilot (added after E09).** Both fixed-p histories contained discarded scouts with better thresholds than their endpoints: 0.063125/0.063136 versus 0.062834/0.062720. These scouts have broader imperfect states, not demonstrated five-input codes. Before finishing the breadth grid, test 1,000 Adam updates from each scout at p=0.0630, lr=0.01/0.03, fixed p versus the current GradPolicy. Eight short trials; two DIFFERENT parent states, not duplicate Adam seeds from one state. Prediction: local gradients can polish rejected states; continuation may move them into a longer-lived basin. If they only approach the same code family, use refinement for precision and seek better initial families for larger threshold gains. Return to E03 after this pilot.

**E06a/E03b — Follow the new ±20 result immediately.** E03 seed 4102 reached p=0.06344865 after independent verification; seed 4101 reached only 0.063296. Repeat ±10 versus ±20 on new seeds 5101/5102/5103 at the same 90-second budget. Keep absolute radius=1, so this isolates the bound range from neighborhood width. Also test nearby bounds ±15 and ±25 on the original two seeds. Prediction: wider bounds may improve the upper tail while increasing variability. If repeats do not reproduce the high result, keep it as a valid saved state but do not recommend the recipe as reliably better.

**E05b — Polish the new best cold state.** Start from the same verified ±20 Bee state, fixed p=0.0634, lr=0.001/0.003/0.01/0.03, 1,000 Adam updates. These are four learning-rate comparisons from ONE state, not independent seeds. The earlier pilot found no threshold gain from continuation during short polishing, so use fixed p first and record the full gradient/weight history. Inspect shorter prefixes afterward.

**E04 — Hidden widths and n coverage.** Main cold-start screen: n=1–7; nh=ceil((n+1)/2), n+1, 2(n+1), and 12, removing duplicates. Use the selected balanced Bee recipe, absolute radius 1 and bounds ±20, with an nv-width ±10 control at each n. Two seeds per setting. Budgets: 30 s at n=1, 90 s at n=2–5, 180 s at n=6–7. Initial p: 0.055 at n=1,2,5; 0.0630 at n=3; 0.060 at n=4,6; 0.062 at n=7. Starts for n=2,4,6 are provisional and will be revisited for finalists.

Prediction: half-width may search more easily, while extra nodes may help only if their larger search space is controlled. More nodes cannot be judged incapable from a poor cold run; smaller models can be embedded by leaving extra nodes unused. If width effects track step size, compare radius scaled by sqrt(D_nv/D_nh). This controls total parameter perturbation, not exact change in the quantum state. Larger-n comparisons must report their much smaller update counts. n=8 gets limited cold checks and a smaller-n checkpoint transfer after verifying that embedding preserves CI.

**E06b — Revisit initial p after changing the bounds.** The earlier start-p screen used ±10. After the ±20 gain, compare p=0.055/0.060/0.062/0.0630/0.0633 at ±20 on seeds 5101/5102; the 0.055 rows reuse E06a. Everything else stays fixed. Prediction: the wider range may supply sharper states, making later starts viable; if late starts still fail, retain the lower start and improve exploration rather than tuning the CI growth gate. These seeds are now part of screening; final confirmation will use fresh seeds.

## Follow-ups queued at 03:50 Toronto

- **E07, transfer and n=8 pilot:** copy the verified five-input state into n=7/8/9 (m=1), and m=2/n=5. Predict the known lower bound survives but extra qubits may initially do nothing. Adam uses 300 updates, p=0.0634, lr=0.01, Gaussian parameter jitter 0.001, two seeds; Bee uses an exact transfer, the reserve continuation rule, and one seed. Label all transfers separately from cold discoveries. Two 300-second cold n=8 Bee runs test practical progress at the measured cost.
- **E05c, cold Adam controls:** n=3/5/7, nh=n+1, p_start=0.02/0.055/0.062, lr=0.003/0.01/0.03, seeds 4101/4102, 90 seconds each. Predict fast local polishing but less reliable basin discovery than Bee. Compare threshold and calls/time, not epochs across optimizers. If Adam wins consistently, emphasize its starts and use Bee only where it supplies different basins.
- **E08, secondary m=2:** n=3/5, nh=n+2, p_start=0.04/0.055/0.062, two seeds, 90/120 seconds. Predict additional reference dimension need not improve the threshold. Report reference entropy for finalists; an unused reference qubit is not evidence of a two-logical-qubit advantage.

These 79 follow-ups require at most 150.5 combined worker minutes, before process startup and validation. They follow the active width screen. Both workers remain enabled; no review hold is applied.

Transfer Bee trials use bounds ±25 with initial_ngh=0.04 (absolute radius 1). The polished source has one coordinate at −20.324, so ±20 would reject or alter it. The source is copied exactly; no clipping is applied. Cold Bee controls keep ±20.

## E10 — Search directly above the three-input threshold

The late winning scout in E03 appeared after p had already reached 0.063375. Test whether starting above that plateau filters fragile basins earlier: n=5/nh=6, bounds ±20, p_start=0.06338/0.06340, balanced Bee versus all-global sampling (stagnation_limit=0), seeds 6101/6102/6103, 180 seconds per trial. Both use 32 candidates/update and the same GradPolicy. This is a different question from the earlier starts, which stopped at 0.0633. Predict fewer accepted initial states, but potentially a larger fraction reaching 0.0634. If both methods fail, near-threshold discovery likely needs lower-p local formation or a different proposal distribution. If global succeeds but balanced does not, spend more calls on fresh scouts at high p. If balanced succeeds more, preserve local refinement. This 12-trial group is inserted after the active width grid and before the transfer/Adam follow-ups. These are new screening seeds, not final independent confirmation.

E06c fills the missing p_start=0.0633 comparisons: ±20 on seeds 4101/4102 and ±10 on seeds 5101/5102, 90 seconds each. Earlier E01b/E06b changed both bounds and seeds; that comparison alone cannot assign causality to bounds. These four runs precede E10.

At 04:03 Toronto, prioritize four already planned cold Adam controls (n=5/nh=6/p_start=0.055, lr=0.01/0.03, seeds 4101/4102) after the active width pair. Adam polished the winning Bee state cheaply, but that does not establish Bee is needed to find it. This small early comparison can redirect the remaining search budget; the width grid resumes immediately afterward. No duplicate runs are added.

## E11 — Test the starting weight distribution

The first four cold Adam controls (n=5, p=0.055, lr=0.01/0.03, two seeds) found no accepted state after roughly 14,000 updates each. Their CI approached zero from below. Test whether the near-product initialization is the obstacle: add Gaussian parameter perturbations with standard deviation 0.3/1/2/4/8, p_start=0.02/0.055/0.062, lr=0.01/0.03, same two seeds, up to 2,000 updates or 30 seconds. All weights and biases are perturbed; phases are included. These are independent random starts, not constructed codes or transferred states. The same seed pairs each scale with the same random direction.

Prediction: an intermediate scale supplies useful entanglement; too small returns to the product-state basin, too large may saturate on a few outcomes. Compare accepted-state rate and final frozen threshold. If any scale helps, test it at n=3/7 and fresh seeds, then extend time. If none helps, retain Bee as the initializer and Adam as a local finisher.

Adaptive budget change: retain the eight n=5 zero-jitter controls at p=0.02/0.062 and lr=0.01/0.03 for 90 seconds each. At n=3/7 retain lr=0.01 across the three p starts, shortened to 30 seconds/5,000 updates. Disable the other 30 unstarted E05c arms and record skip_reason in queue.json. E11's 60 short trials replace that budget and run after the width screen, before E06c/E10. Disabled arms are untested, not failed experiments.

E06d repeats n=5 widths nh=3 and nh=12 at p_start=0.055, bounds ±20 and radius 1 on seeds 5101/5102/5103, 90 seconds each. The existing E06a nh=6 rows supply exactly matched controls. The original width pair gave no ≥0.0634 state at nh=3 but one at nh=6 and nh=12. Predict a higher hit rate at the wider choices; if the new seeds do not repeat it, retain a multi-start recommendation rather than attributing one lucky result to architecture. These six runs follow E11/E06c and precede E10.

R07 is a bounded reference check, not training: at n=3/5/7 vary the two repetition-state probabilities q and 1−q over q=0.5 down to 1e-4. Predict the balanced state may remain strongest, but do not assume maximal reference entanglement is required by the objective. A biased improvement would motivate preserving/refining that amplitude imbalance; no gain keeps the balanced reference as a useful comparison only. Save every fixed-state bracket separately from RBM discoveries.

E05d now applies the same short finish to the best verified cold Bee state at each n=1–7: 300 Adam updates, lr=0.01/0.03, fixed p=parent_threshold−0.00005, no continuation. The two rates share one parent and are not independent discoveries. This tests whether the quick n=5 finish generalizes and supplies reproducible final states; it runs before E11.

E06e checks whether n=7/nh=16's new high-threshold hit repeats: compare nh=8/16 on seeds 5101/5102/5103, ±20, p_start=0.062, 180 seconds each. The first pair found a ≥0.0634 state only at nh=16. If it repeats, use that width for the longer n=7 confirmation; otherwise preserve both widths and report seed variability. The six runs follow E06d, before E10.

E13 tests a new lead immediately: E11 at n=5/nh=6, Gaussian std=0.3, p_start=0.02, lr=0.03 reached ≥0.06345 on both original seeds in about 12 seconds/2,000 updates. Run exactly that recipe on five fresh seeds 7101–7105 before recommending it. First prioritize the four existing zero-jitter n=5/p=0.02/lr=0.01/0.03 controls (90 seconds) to distinguish initial p from the added perturbation. Predict the lower start and nontrivial initial entanglement interact; if zero jitter works equally well, do not credit the noise scale. These are cold random starts, separate from Bee/Adam checkpoint polishing.

The active zero-jitter Adam controls at n=5/p=0.02 also reached the five-input threshold before their time cap. E13 therefore adds the simpler default-initialization recipe: p=0.02, lr=0.03, nh=n+1, 2,000 updates, fresh seeds 7101–7103 across n=1–7. n=5 gets seeds 7104/7105 and lr=0.01 as well; n=7 also gets nh=16. Time ceilings are 30 seconds for n<=5 and 150 for n=6/7, so the larger models can reach the same update count. Compare these with the five already queued std=0.3 n=5 starts; do not assign the earlier improvement to added noise without this control.

## E14 — Re-test continuation on the successful cold Adam route

The default model at p=0.02 can also find high-threshold n=5 states; p=0.055 failed. Gaussian std=0.3 and default starts have complementary failures across the five fresh seeds. Hold lr=0.03, nh=6 and 2,000 updates, then test default-initialization caps 0.0001/0.002/0.01/0.05, warmup 0/25/100/500, targets 1e-7/1e-6/1e-5/1e-4 (min_ci follows target), growth windows 1e-6/1e-5/1e-4, and fixed p=0.02. A smaller std=0.3 subset repeats reference/caps0.0001,0.01/warmup100/fixed-p controls. Use fresh screening seeds 8101–8103: 54 short trials, not selected because of earlier successes/failures.

Prediction: too much early low-p fitting or slow continuation can pick a higher-CI, shorter-lived state; immediate continuation should improve later threshold. A modest warmup may instead help form the code, so measure it. If window/target changes only timing, stop fine tuning them. If fixed-p matches continuation at equal updates, narrow the central observation to the settings where rejection of longer-lived states was actually demonstrated. This group follows E11, before further Bee repeats.

The first n=7 E13 trials hit the 150-second ceiling before 2,000 updates: full continuation computes an additional p gradient each update, whereas the 17-second/300-update polishing measurement had no policy. Raise the two unstarted nh=16 trials to 300 seconds so they can reach 2,000 updates. Keep completed/active budgets intact and report their actual epoch counts; this part of the screen is not an exact matched-epoch comparison. Longer n=7 tests remain planned.

## E12 — Longer n=7 search, comparable calls to the small-n screen

Queue four n=7/nh=16 runs on fresh seeds 9101/9102, each up to 100,000 objective calls or 30 minutes. The n=5 90-second winning trial used about 109,000 calls; n=7's three-minute width runs used only about 11,000. Compare two practical recipes: cold p=0.062, bounds ±20, normal GradPolicy; versus the learned/refined n=7 checkpoint at p=0.06344, bounds ±25, reserve policy. Both use balanced five-site Bee allocation and absolute radius 1. The warmer recipe needs ±25 because its polished weights can exceed ±20.

This is a pipeline comparison: initialization, starting p, bounds and reserve handling differ together. Do not credit a single factor for a difference. Predict longer cold search increases the chance of reaching a five-input-level basin; warm search preserves that lower bound while testing for a better state. No gain from either suggests proposals/basins, rather than merely the short update budget, are the next bottleneck. Keep every member/history and report actual calls/time. These four runs follow the already queued m=2 screen, leaving the final hour for selected follow-ups and verification.

E09b audits all recorded Adam current vectors plus the initial vector for E14 default-initialization warmup100/warmup500/fixed-p controls (three seeds each). Compare with each run’s own reported final candidate, improving by at least 1e-6 before refining a bracket. Prediction: low-p training may discard a better-threshold earlier state. If no higher state was ever recorded, describe a changed optimization path rather than a demonstrated discarded five-input state. Keep archive selection separate from native optimizer results and record scan completeness/cost.

## E15 — Held-out n=5 confirmation

E14's cap=0.01 reached ≥0.0634 on all three screening seeds for both original and std=0.3 initializations; cap=0.0001 did not. Confirm cap=0.002 versus 0.01, each with std=0/0.3, on five untouched n=5 seeds 9101–9105. Hold p_start=0.02, lr=0.03, nh=6, 2,000 updates. Report individual hit rates AND the two-initialization portfolio's rate per base seed; its cost is the sum of both branches, not one branch's time. These 20 trials precede the remaining queue after active work.

## E16 — Does that cap transfer across problem sizes?

At n=2/4/6/7, nh=n+1 and default initialization, compare cap=0.002/0.01 on the SAME fresh seeds 9201–9203, p_start=0.02 and lr=0.03. Up to 2,000 updates; ceilings 30/30/150/300 seconds respectively. The n=5 recommendation is not automatically a recommendation for other n. Predict a faster schedule might avoid the poorer even-input/full-seven families seen in E13; if neither cap changes them, prioritize broad search or explicit transfer of a better smaller state. These 24 runs follow E15, before the remaining Bee/m=2 groups.

E05e adds 1,000 fixed-p Adam updates (lr=0.03) to the n=4/6 E05d states. Their fine checks were still about 2e-7/7e-8 below the corresponding embedded repetition reference. This short check asks whether the extra finish closes that small numerical gap; it is not a new basin discovery or evidence for a broad hyperparameter gain. Keep its few added seconds separate from cold-search cost.

## E17 — Final n=5 repeatability check

E15's five held-out seeds gave 5/5 for default initialization with either cap=0.002 or 0.01, and 5/5 for std=0.3 with cap=0.002. The combination std=0.3/cap=0.01 fell to 3/5, despite 3/3 in screening: the cap and initialization interact. Default cap=0.01 also reduced median peak CI from 0.01635 to 0.00516 bits and median time to positive CI at p≥0.0634 from 0.738 to 0.606 seconds in this five-seed set.

Confirm the three remaining recipes on ten untouched seeds 10001–10010, 2,000 updates each. This tests the simpler default cap=0.01 against the old cap and the std=0.3 fallback. Report both individual and two-branch portfolio hit rates with combined compute cost. It precedes the remaining unstarted E16/Bee work after active trials. These are new confirmation seeds; do not count repeated recipes on one seed as independent initial models.

E19 first examines saved E17 default/cap=0.01 snapshots at 100/300/500/1,000/2,000 updates, with no retraining. Predict the five-input basin is found early and later epochs mostly polish it. If an early prefix reaches p≥0.0634 on all ten seeds, test 300 fixed-p Adam finishing updates at p=0.0634 from EVERY seed in that prefix, not just the best one. Compare total stage time and final threshold with the full 2,000-update route. A failed early prefix means keep more continuation updates. Prefix times are cumulative within their source trial, not differences between listed rows.

E19 prefix result: 100 updates reached p≥0.0634 on 8/10 seeds; 300 updates reached it on 10/10 (mean saved training time 2.16 seconds, thresholds 0.0634311–0.0634461). Test a NEW Adam instance for 300 fixed-p updates at p=0.0634 from each of those ten 300-update best-weight snapshots. This resets Adam moments; it is not a resume of the original optimizer. Compare with each parent’s 2,000-update result. The prospective shorter route still needs a CI check at its switch point on future seeds.

E18 adds a secondary m=2 Adam control beside the already planned Bee screen: n=3/5, nh=n+2, p_start=0.02, lr=0.03, default initialization, caps0.002/0.01 and seeds9401–9403. Use 2,000 updates, time ceilings30/150 seconds. Predict cold training may effectively use only one reference degree of freedom, so report reference entropy/rank for the best states. A higher threshold at rank>2 would motivate a dedicated m=2 follow-up; tying the m=1 bound with an unused reference is only a valid transfer of performance. These twelve short trials run before the long E12 group.

E05f polishes the new n=5/nh=3 winning Bee state (E06d, seed 5101): 300 fresh Adam updates, lr=0.03, fixed p=0.0634. All widths nh=3/6/12 now have one ≥0.0634 hit in five matched seeds. The half-width state is less refined, so test whether its remaining gap is local quality rather than claiming a hidden-node capacity limit from its raw score.

E05g adds 1,000 fixed-p fresh Adam updates after E05f: its first 300 updates improved the half-width n=5 state but left a few e-6 gap. This tests whether longer local finishing closes it; the old result is retained.

**E12 revision after width confirmation:** nh=16's high n=7 result did not repeat on the three new short-run seeds, whereas nh=8 had a higher median on those three new seeds. Replace the two unstarted warm/100k trials with cold nh=8 controls. E12 now compares cold nh=8 versus nh=16 on the same seeds 9101/9102, p_start=0.062, bounds ±20, radius=1, normal GradPolicy and 100,000-call/30-minute ceilings. Four trials remain enabled; total long-run budget is unchanged. Predict matched call counts will distinguish slow formation from a lasting width penalty. Warm transfer is still measured in E07; a long warm search is left for later rather than mixed into this architecture comparison.

For the revised E12 comparison: if both widths recover the high threshold, favor the simpler width and its measured cost. If only one recovers it on both seeds, repeat that choice. If neither does, change the proposal/start distribution before simply adding more hidden nodes. Two seeds cannot establish a capacity limit.

R08 is an explicitly post-hoc saved-state diagnostic: extract the actual winning scout at E03 epoch2283, verify its cached CI, then hold its weights fixed at proposed starts0.06338/0.0634. Compare with subsequent foraging and Adam states. This explains one observed route; it does not estimate a general success rate for late starts. No new optimization is performed.

R09 checks the proposal distribution after the direct-high-p failures. Sample 1,000 evenly spaced actual global candidates from E10 n=5/nh=6/p=0.0634, then compare each ±20 draw with the same vector scaled to ±10. Predict larger bounds create more nearly unentangled reference states and zero-CI proposals. Measure reference entropy and cached/recomputed CI; if entanglement is usually substantial instead, the problem is poor encoding rather than mostly product proposals. This is a sampled post-hoc diagnostic, not a success-rate estimate for a new optimizer.


E05h finishes the best cold m=2 states at n=3/5 with 300 fresh fixed-p Adam updates, lr=0.03, p=parent threshold−5e-5. All 24 m=2 screen states have now passed independent checks and use approximately one bit of reference entropy. Predict this cheap finish closes their remaining small threshold gap while the extra reference remains effectively unused; a meaningful second reference contribution would instead justify a dedicated m=2 search. These two short trials run after E12 and do not replace its matched call budgets.


## E21 — Hidden width for the successful Adam recipe

The Bee width screen cannot choose Adam's width after the optimizer recommendation changed. Compare nh=3/12 at n=5, default initialization, p_start=0.02, lr=0.03, cap=0.01 and 2,000 updates. Seeds 10001–10010 reuse the exact E17 nh=6 controls; these are matched architecture comparisons, not new independent confirmations of nh=6. The two widths add 20 short runs after E12 and the m=2 finishes.

Predict nh=3 may match the five-input-level hit rate at lower parameter cost; nh=12 may change basin selection without improving the threshold. If a narrower width loses hits, keep nh=6. If all match, compare actual time and final precision before changing the default; a few microseconds or one lucky state is not a meaningful architecture win.

## E20 — Close the direct-high-p seed confound

After E21, repeat E10's balanced/all-global n=5/nh=6 settings at p_start=0.055 on the SAME seeds 6101–6103, bounds ±20, radius 1, 180-second ceilings. This adds six trials, about nine elapsed minutes with two workers; the hard 08:15 Toronto training cutoff still applies. Long n=7 calls stay ahead of these follow-ups.

Predict the lower start permits positive-CI states to form before reaching the threshold. Compare positive training CI and frozen thresholds with each seed's high-p controls. If only balanced search helps, local formation matters; if both help, starting noise is a stronger explanation than local recruitment alone. If neither helps, do not credit initial p as a cure for this proposal distribution. Retain the direct-high-p failure result even if this follow-up succeeds.


E09c audits the completed long n=7 histories against each run’s own reported witness, with a 1e-6 improvement test and 180-second ceiling per history. First audit the completed nh=16 pair while nh=8 trains. A recovered stronger state would expose selection loss and become a polishing candidate; a completed scan with no improvement means the recorded candidates did not beat that bound at this resolution. Time-limited scans must be labelled partial, with visited and total counts. The audit does not alter training or its original scores.


E05i will finish ALL four E12 long-run states with 300 fresh fixed-p Adam updates, lr=0.03 and p=parent reported threshold−5e-5. Build these configs from completed summaries; do not select only the high-threshold parents. Predict both widths can polish their stronger basin near the existing record, while the lower basins may persist. This distinguishes local precision from new-basin discovery and gives a paired search-plus-finish comparison. These four short trials will follow the already queued controls, within the hard training cutoff.


Wall-time note for E12: the nh=8 pair overlaps the bounded archive analysis of the completed nh=16 pair. Compare actual objective-call counts and outcomes; do not attribute a wall-time difference to hidden width alone. Training trajectories use one Torch thread and separate random generators.


## E22 — Use the remaining training slot for half-width n=7

Both nh=8 and nh=16 have now reached p≥0.0634 on one of the two long-run seeds, with opposite successes. Add nh=4 (half nv) on the SAME seeds 9101/9102, p_start=0.062 and the same Bee/policy settings. Run last, with 60,000-call ceilings and the unchanged 08:15 Toronto training cutoff. Compare goal attainment with the first 60,000 calls of E12, rather than its longer 100,000-call endpoint. If the cutoff yields fewer calls, use the corresponding matched prefix and label it.

Predict the smaller search may still find the five-input-level basin; more hidden nodes are already not a universal advantage. A miss does not establish capacity failure: the learned n=5/nh=3 state can fit inside n=7/nh=4 with unused added units. The four planned short E12 finishes take priority before this last pair. No further exploratory groups are planned before the cutoff.


E07b refreshes the final transfers from the latest best saved parents for m=1/n=8,9 and m=2/n=5. The earlier E07 transfers used a slightly weaker parent, differing by about 6e-8 in p. Use the existing driver for ONE Adam update at lr=0, with no policy/jitter, so weights remain unchanged. These are transfer checks, not learning or independent discoveries. They run before the final E22 pair; report their count separately and verify unchanged weights.


E05j is conditional on E22 finishing at least 90 seconds before the cutoff. If so, apply the same fresh 300-update fixed-p Adam finish (lr=0.03, p=parent threshold−5e-5) to BOTH half-width parents. This checks local precision as for the other four long-run parents. It is not an equal-total-call comparison: the E12 parents trained longer before polishing. The matched-prefix comparison remains before all finishes. If the time condition fails, leave this finish untested rather than cross the cutoff.


## Original time allocation (Toronto)

| Toronto time | Work | Why now |
| --- | --- | --- |
| 01:00–01:30 | Verify CI evaluation; measure memory, speed, threads and plotting cost. | Sets safe n and fair budgets. |
| 01:30–02:30 | Screen initial p and architecture at representative n. | A bad start can hide every later improvement. |
| 02:30–04:30 | Compare continuation cadence and Bee breadth. | Test the central observation using matched seeds and budgets. |
| 04:30–06:30 | Expand useful settings across n; compare short Adam refinement. | Spend time where screening found a real gain. |
| 06:30–08:15 | Repeat winners, probe the largest practical n, and try m=2. | Check repeatability and how settings transfer. |
| 08:15–09:00 | Re-evaluate saved witnesses, finish plots, lessons and next actions. | End with verified results and a usable handover. |

Timings are allocations, not promises to finish every grid. Changes must name
what evidence changed the order.
