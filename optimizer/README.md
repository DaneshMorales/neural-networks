# Optimizer specification

`Model` represents the neural state. `Optimizer` controls optimization.
Continuation and graphing are separate policies passed to the optimizer.

**Status:** raw-basis RBM construction and the shared lifecycle are implemented.
Adam/Bee/PSO updates and objective refresh are placeholders. Requirements for
those methods are specified below; concrete policies and history fields come later.

## ProblemConfig

```text
ProblemConfig = {
    m : int,                             # Reference-qudit count.
    n : int,                             # Input-qudit/channel-use count.
    dR = 2 : int,                        # Reference-qudit dimension.
    dA = 2 : int,                        # Input-qudit dimension.

    basisType = "raw" | "schmidt",        # Defaults to raw in current constructor.
    encoding = "d-ary" | "one-hot" | "bitstring",

    p : float | tuple[float, ...],        # Channel error parameter(s); no default.
    channelType = "Depol" | "TwoPauli" | "IndepXZ" | "GAD" | ...,

    modelType = "FF" | "RBM",
    modelSpec : Any                      # FF layer structure or RBM hidden count.
}
```

- `raw`: standard-basis amplitudes. `schmidt`: Schmidt representation, pending.
- `d-ary`: one value in `[0, 1]` per qudit. `one-hot`: `dR`/`dA` entries per
  qudit. `bitstring`: binary encoding of the qudit's basis index.
- RBM currently uses `modelSpec={"nh": positive_int}`: the hidden count in each
  amplitude/phase RBM. Visible count `nv` comes from the encoded input width.
  The FF layer-specification format is deferred.
- The objective owns channel evaluation and Kraus generation. `Model` stores
  `p`/`channelType` but does not apply them. GAD tuple length/order and custom
  channel integration are deferred.

Current constructor cases:

```text
Missing m/n/encoding/modelType  -> KeyError when that field is read.
Non-raw basis / non-RBM model   -> NotImplementedError.
Unknown encoding               -> currently UnboundLocalError in inputLabels.
modelSpec={nh: positive int}    -> construct RBM.
Legacy nh, modelSpec absent/None -> use nh; normalize internal modelSpec.
Both counts agree / disagree   -> accept / ValueError.
Non-dict modelSpec / no nh key -> ValueError.
Missing/invalid selected count -> ValueError; bool and float are rejected.
```

The config is deep-copied. Extra top-level keys are stored but unused; extra
RBM modelSpec keys are discarded. Count/dimension bounds and channel parameters
are not currently validated. Construction does not validate the full CI problem.

## OptimizerConfig

```text
OptimizerConfig = {
    optimizerType = "Adam" | "Bee" | "PSO",  # Required; case-sensitive.
    **kwargs : Any                          # Selected backend's hyperparameters.
}
```

Hyperparameters sit alongside `optimizerType`, not inside a nested dictionary.
These schemas give native library defaults and meanings. Placeholder constructors
currently copy kwargs without applying defaults, validating them, or creating a
native optimizer. Backend validation will be implemented with the updates.

```text
AdamHyperparams = {
    lr = 0.001 : float,                  # Update step size; >= 0.
    betas = (0.9, 0.999) : (float, float), # Gradient/squared-gradient decay; each in [0, 1).
    eps = 1e-8 : float,                  # Denominator stability term; >= 0.
    weight_decay = 0 : float,            # L2 penalty coefficient; >= 0.
    amsgrad = False : bool,              # Maximum past variance estimate.
    foreach = None : bool | None,        # Group tensor operations.
    maximize = False : bool,             # Native ascent flag; adapter sign convention pending.
    capturable = False : bool,           # Allow CUDA graph capture.
    differentiable = False : bool,       # Track gradients through the update.
    fused = None : bool | None           # Use a fused implementation.
}

BeeHyperparams = {
    n_scouts = 10 : int,                 # Global-search scouts, excluding sites; >= 0.
    n_sites = 5 : int,                   # Selected sites searched locally; > 0.
    n_elite_sites = 1 : int,             # Elite subset; 0 <= value <= n_sites.
    n_foragers_site = 10 : int,          # Recruits per non-elite site; > 0.
    n_foragers_elite = 15 : int,          # Recruits per elite site; > 0.
    stagnation_limit = 10 : int,         # Failed searches before abandonment; >= 0.
    shrink_factor = 0.2 : float          # Fractional radius reduction; in [0, 1].
}

PSOHyperparams = {
    num_particles = 100 : int,           # Swarm size.
    inertial_weight = 0.9 : float,        # Retention of previous velocity.
    cognitive_coefficient = 1 : float,   # Attraction to personal best.
    social_coefficient = 1 : float,      # Attraction to swarm best.
    min_param_value = -10 : float,       # Lower parameter bound.
    max_param_value = 10 : float         # Upper parameter bound.
}
```

Current factory cases:

```text
Adam / Bee / PSO selector     -> corresponding subclass.
Missing or unknown selector  -> ValueError; no default selection.
Extra/typo key               -> copied without validation or use.
Nested hyperparams={...}     -> copied as one value, not unpacked.
Non-dict/non-string selector -> outside contract; no dedicated type validation.
```

Use `generateOptimizer` for selection. Direct subclass constructors currently
bypass selector validation. Adam's sign convention and Bees search-space/bound
settings must be finalized with their implementations.

## Classes and fields

```text
Model(problemConfig)
    model          : underlying neural model
    problemConfig  : independent config copy
    labels         : encoded basis inputs
    params         : live parameter references, in fixed order
    num_parameters : total scalar parameter count
    nv             : RBM visible count, equal to encoded input width

Optimizer(model, optimConfig, *, objective=None,
          continuationPolicy=None, graphingPolicy=None)  # abstract
    model          : caller's live model, not copied
    optimConfig    : independent config copy
    objective      : objective(model), a real scalar to maximize
    bestModel      : independent best-candidate snapshot
    epoch          : completed backend-update count, initially 0
    history        : accumulated records, initially []
    continuationPolicy : optional continuation object, held by reference
    graphingPolicy     : optional display object, held by reference

    AdamOptimizer : owns the gradient optimizer and its moments
    BeeOptimizer  : owns sites, recruits, and their scores
    PSOOptimizer  : owns particles, velocities, and personal-best state
```

`generateOptimizer(model, optimConfig, ...)` returns the selected subclass and
accepts the same objective/policy keyword arguments shown above.
Construction does not evaluate the objective: the initial bestModel is an
unevaluated copy of the starting model. `objective=None` supplies no default CI.
Adam's eventual update requires a differentiable Torch scalar.

Objective and policies are held by reference. Config values must support
`deepcopy`. Callable types and policy methods are not checked at construction.

## Model methods

```text
getState() -> complex tensor [dR**m, dA**n]
    Evaluate current parameters; divide by the global amplitude norm.
    Numerical overflow/invalid normalization is not checked by the wrapper.

getParams() -> live parameter-reference list
    RBM order: amplitude, then phase; each network's parameters() order.
    Do not replace/reorder entries. In-place updates affect the actual model.

setParams(position) -> None
    Copy absolute values into parameters in list order.

shiftParam(displacement) -> None
    Add values in list order. Repeated calls accumulate.
```

Set/shift convert to Torch once using the first parameter's dtype/device.
Any input shape with the correct scalar count is accepted. The parameter list
must be nonempty with a common dtype/device. Wrong count or nonfinite values
raise `ValueError` before mutation. Updates preserve tensor objects and do not
record gradients. Use setParams for absolute swarm positions.

## Optimizer methods

### `_step()` — implemented by each backend

Perform one update at a fixed objective. Subclass obligations:

```text
First update        -> evaluate the starting model as an incumbent.
Better candidate    -> save an independent copy in bestModel.
Worse/equal score   -> retain bestModel; ties do not replace it.
Nonfinite score     -> raise FloatingPointError; do not publish it as best.
Objective exception -> propagate it; do not append a completed-update record.
Successful update   -> append one history record; no epoch increment or policy calls.
```

Leave the live model at Adam's current iterate or Bee/PSO's best current member.
The subclass owns score caches. Inside _step, the pending step index is epoch+1.
Return a backend result; the shared result schema is deferred. On failure,
model/backend mutations are not automatically rolled back.

### `step()` — shared lifecycle

```text
_step() -> epoch += 1 -> continuation.afterStep() -> graphing.afterStep()
```

Return the backend result unchanged. Failure cases:

```text
_step raises        -> no epoch increment or afterStep hooks.
Continuation raises -> skip graphing; completed update/counter/history remain.
Graphing raises     -> completed update/counter/history remain.
```

Exceptions propagate. Direct step calls do not invoke graphing start/finish.

### `train(epochs, showProgress=True)`

- `epochs` counts additional updates; repeated calls retain all training state.
- Accept a nonnegative Python int. Bool, negative, fractional, or string values
  raise `ValueError` before hooks run.
- Zero: no update; graph start/finish still run. Return the existing history.
- Return the live history list, not a copy. The backend owns record appends.
- `showProgress` controls tqdm independently of graphing; currently truth-tested.
- Call graph start before updates. On exit, close tqdm then call graph finish,
  including after a start/update/policy failure. Cleanup exceptions propagate;
  they can mask earlier exceptions or prevent later cleanup.

### `getBestModel()`

Return a deep copy of bestModel without evaluation. Mutating that copy leaves
the optimizer independent. Before evaluation, the snapshot is the starting model.

### `refreshObjective()` — implemented by each backend

Rescore the live model, incumbent, and every retained population/personal-best
candidate used for comparisons. Reselect bestModel using those new scores;
never compare old-p and new-p scores. Return None without changing epoch,
appending history, rewriting earlier records, or invoking policies. Backend
implementation and recovery from failed rescoring remain pending.

### `updateOptimConfig(config)`

Use a complete replacement config, including optimizerType; no merge.
Return a fresh optimizer from an independent best-model copy, with epoch zero
and empty history. The old model/backend state remain independent. Objective
and policies are shared references, retaining their state. An invalid selector
raises `ValueError` without replacing the old instance.

```python
optimizer = optimizer.updateOptimConfig({"optimizerType": "Adam", "lr": 1e-3})
```

## Policy contracts

```text
ContinuationPolicy.afterStep(optimizer) -> None
    Read the completed update after epoch increments.
    On changing p: rebuild the objective's channel/Kraus operators, then call
    refreshObjective() before returning. Config edits alone do neither.
    Do not take another update or rewrite completed history.

GraphingPolicy.start(optimizer) -> None
    Prepare/reuse the display before train(); default no-op.

GraphingPolicy.afterStep(optimizer) -> None
    Read state after continuation; leave numerical state/history unchanged.
    Live scores may use a new p; the completed record belongs to the old p.

GraphingPolicy.finish(optimizer) -> None
    Finalize the display; default no-op. Tolerate partial setup.
```

Both policies are optional. Bounds, continuation triggers, plot toggles, and
refresh scheduling belong to their future policy implementations. Detailed
history fields, tuning targets, FF/Schmidt construction, and channel integration
remain deferred. The legacy CITrainer stays separate from this interface.
