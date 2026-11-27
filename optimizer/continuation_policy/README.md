# p continuation

A policy chooses **Δp** from short summaries. The optimizer updates p, rebuilds
the channel when needed, rescores its retained models, and then updates the plots.
The same policies work with Adam, Bee and PSO. No policy means no continuation work.

```python
from optimizer import NaivePolicy, GradPolicy, generateOptimizer

policy = NaivePolicy(every_epochs=10, p_step=0.0001, max_p=0.065)
optimizer = generateOptimizer(model, optimConfig, objective=computeCI,
                              continuationPolicy=policy, graphingPolicy=plotter)
history = optimizer.train(100)
```

## NaivePolicy

```python
NaivePolicy(every_epochs=10, p_step=1e-4, max_p=None)
```

| Parameter | Accepted values | Meaning |
| --- | --- | --- |
| `every_epochs` | Python int > 0 | Updates to wait at each p before advancing. |
| `p_step` | finite real > 0 | Fixed p increment. No CI or gradient condition. |
| `max_p` | finite real or `None` | Optional p ceiling; shorten the final step to reach it. |

The interval starts at the initial observation and restarts after each successful
p change. Repeated `train()` calls continue the interval; they do not reset it.

## GradPolicy

```python
GradPolicy(growth_threshold=1e-6, target_ci=1e-6, min_ci=1e-6,
           max_step=1e-4, max_p=None,
           dynamic_window_decay=True, window_decay=0.9,
           decay_patience=50, min_growth_threshold=None)
```

| Parameter | Accepted values | Meaning |
| --- | --- | --- |
| `growth_threshold` | finite real > 0 | Initial required CI gain since a p stage began; may decay. |
| `target_ci` | finite real | Predicted CI **after** advancing p; not the amount to drop. |
| `min_ci` | finite real | Do not advance when current CI is below this value. |
| `max_step` | finite real > 0 | Maximum increment per decision; limits the linear approximation. |
| `max_p` | finite real or `None` | Optional p ceiling. |
| `dynamic_window_decay` | bool, default `True` | Set the decay wait from twice the running mean of completed p-stage waits. False uses fixed patience. |
| `window_decay` | finite real, 0 < value < 1 | Multiplier retained per reduction. Default `0.9` retains 90%, removing 10%. |
| `decay_patience` | Python int > 0 or `None` | Initial fallback wait; also the fixed-mode interval. Default 50 is provisional. `None` disables all window decay. |
| `min_growth_threshold` | finite real > 0 or `None` | Effective-window floor, at most the initial threshold. `None` uses `growth_threshold / 1000`. |

Use the optimizer's **best CI and its matching weights**. Once the growth and
minimum-CI conditions hold, a negative slope gives:

```text
Δp = min(max_step, (CI - target_ci) / (-dCI/dp))
```

Also cap at `max_p`. Wait if CI is at/below the target, the slope is missing or
nonnegative, or the ceiling is reached. After stepping, use the **actual rescored
CI** as the next growth baseline. A step cap or channel nonlinearity can leave CI
away from the target; this proof of concept does not perform a line search.

### Growth-window decay

A completed wait counts optimizer updates from the start of a p stage to its
successful p change. Dynamic mode uses the arithmetic mean of these completed
waits. If the growth gate remains unmet for **more than twice that mean**,
multiply the effective window by `window_decay`, capped below by
`min_growth_threshold`. For example, completed waits of 20 and 30 give a mean of
25: wait 50 still does not decay; the next check after 50 can reduce the window.

A reduction restarts the wait, so subsequent epochs do not immediately reduce it
again. A successful p change also restarts the clock and CI baseline, retaining
the smaller window. The mean uses the full completed stage duration, including
any waits before earlier reductions. Zero-duration manual p changes are excluded.
Completed waits enter the mean when their `p_step` summaries reach the next check.

Before the first completed wait, use `decay_patience`. With
`dynamic_window_decay=False`, use that fixed interval throughout. Meeting the
growth gate restarts the wait even if another CI/slope condition blocks a p step.
At the p ceiling, no further decay is issued. At the window floor, reductions
stop; p steps still require positive measured growth and the existing CI/slope gates.

The configured `growth_threshold` stays unchanged; `current_growth_threshold`
shows the effective value. Repeated `train()` calls retain the schedule. The
policy derives its state from summaries and caches new observations; repeated
checks of the same records do not add decay events.

### Tuning target

Treat the best CI evaluated at each p as the CI of a variable, trained state.
Tune toward a **low, roughly flat, steadily declining CI-vs-p envelope** near the
observed threshold. A large CI reserve followed by the rapid terminal drop seen
in these runs motivates comparing earlier or larger p advances.

Use `growth_threshold` and its decay for cadence, `target_ci` for the predicted
CI left after an advance, and `max_step` for the p-increment cap. If that cap keeps
the step small, CI can remain well above the target. Judge changes using measured
`dci_dp`, the actual rescored `ci_after`, and the near-zero plots.

`dCI/dp` holds model weights fixed. It does not differentiate through training.
GradPolicy requests one extra objective evaluation per update on an independent
best-model copy. The objective must return a finite Torch scalar connected to p;
casting/detaching p breaks this derivative and raises an error. A computed zero
derivative is valid and causes no step. NaivePolicy does not request derivatives.

## Policy interface

Subclass `ContinuationPolicy` and implement:

```python
def checkIf_step(self, history) -> float:
    # history is a read-only tuple of ContinuationSummary objects.
    return 0.0  # finite, nonnegative increment; 0 means wait
```

Set class attribute `needs_p_gradient = True` to receive derivatives. Summaries
are frozen records; all values are plain Python scalars:

| Field | Meaning |
| --- | --- |
| `epoch: int` | Completed optimizer updates. |
| `p: float` | p used for this CI. |
| `ci: float` | Backend's cached `bestValue` at this p. |
| `dci_dp: float \| None` | Fixed-weight derivative, requested on update records only. |
| `event: str` | `initial`, `update` before continuation, or `p_step` after rescoring. |
| `objective_version: int` | Backend's objective-refresh counter. |

Empty history returns 0. The input includes the current completed update. A
successful p change adds a `p_step` record at the **same epoch**, with the new p
and actual CI. Policies inspect summaries; they do not change models or run steps.

## Updating p and channel operators

`optimizer.updateP(new_p)` sets an **absolute** p and refreshes all backend scores.
If the model supplies `updateP(p)`, it is called for both live changes and gradient
probes. A model caching channel operators can implement:

```python
def updateP(self, p):
    self.problemConfig["p"] = p
    self.kraus = getDepolKraus(p)  # Keep the Torch graph when p is a tensor.
```

Otherwise the optimizer assigns `model.problemConfig['p']`. Your objective must
rebuild the channel from that value on every call. Playground's existing
`computeCI(model)` already does this; it needs no replacement.

Only scalar p is supported. Set `max_p` for your channel's valid range; no universal
channel bound is assumed. Equal p does nothing. A failed update restores the old
p/channel through the same hook and preserves cached backend scores. Errors
propagate; the preceding optimization update remains completed.

## Logs and methods

- `optimizer.continuationHistory`: initial, every update, and post-p-step summaries.
- `optimizer.pHistory`: successful changes only. Each dictionary contains `epoch`,
  `p_before`, `p_after`, `p_step`, `ci_before`, `ci_after`, `dci_dp`, `predicted_ci`,
  and `objective_version`. Compare predicted and actual CI to assess the approximation.
- `optimizer.getPGradient()`: compute fixed-weight dCI/dp at the current best model.
- `optimizer.pGradientEvaluations`: extra objective calls made for these derivatives.
- `optimizer.history`: unchanged backend update records, paired with their original p.
- `policy.current_growth_threshold`: current effective growth window.
- `policy.average_wait` / `policy.completedWindowWaits`: running mean (`None`
  before any completion) and its positive completed-stage epoch counts.
- `policy.windowHistory`: one diagnostic per processed update: `epoch`, `p`, `ci`,
  `ci_growth`, `growth_threshold`, `waited_epochs`, `average_wait`, `decay_after`,
  `decay_mode`, `decayed`, `proposed_p_step`, and `reason`. Proposed steps are
  decisions; `optimizer.pHistory` records successful changes.
- `policy.decayHistory`: reductions computed from these summaries, with `epoch`,
  `p`, `ci`, `ci_growth`, `waited_epochs`, `old_threshold`, `new_threshold`,
  `average_wait`, `decay_after`, and `decay_mode` (`bootstrap`, `dynamic`, or `fixed`).
  Logs describe the most recently checked history; a fresh/replaced history can
  reconstruct them. No extra objective evaluations are used for window decay.

Population rescoring remains in each backend's `refreshHistory`; Adam's existing
plotter observes its refreshed scores. Graphing and tqdm run after continuation.
Legacy `afterStep(optimizer)` hooks remain accepted for existing callers; they
manage their own p changes. New policies should use `checkIf_step`.

All three plotters support `ci_vs_p=True` and `p_vs_epoch=True`. CI vs p shows
best-CI progress at fixed p, explicit before/after p changes, and a latest-best
star. PSO and Bees also show population samples at their recorded p; Bee samples
keep site colors. Saved summaries allow these panels to be reconstructed after
training without evaluating CI again. See [plot configuration](../README.md#continuation-plots-adam-pso-and-bees).

CI plots show an opaque zero line; negative best-CI markers use x. The p schedule
marks the highest observed p with strictly positive CI using a hollow red circle.
Add `zoomed_in=True` for thin near-zero copies of the enabled CI panels;
`zoom_ci_limits=(-1e-5, 1e-5)` controls their CI range.
