# Optimizer specification

`Model` represents the neural state. `Optimizer` controls optimization.
Continuation and graphing are separate policies passed to the optimizer.

**Status:** Adam training, objective refresh, raw-basis RBM construction, and the
shared lifecycle are implemented. Bee/PSO updates and concrete policies remain
placeholders. Adam has a minimal numeric history; richer records come later.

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
These schemas give parameter defaults and meanings. Adam validates its config,
fills defaults, and creates native `torch.optim.Adam`. Bee/PSO constructors still
copy kwargs without validation or native optimizer creation.

```text
AdamHyperparams = {
    lr = 0.001 : float,                  # Update step size; >= 0.
    betas = (0.9, 0.999) : (float, float), # Gradient/squared-gradient decay; each in [0, 1).
    eps = 1e-8 : float,                  # Denominator stability term; >= 0.
    weight_decay = 0 : float,            # L2 penalty coefficient; >= 0.
    amsgrad = False : bool,              # Maximum past variance estimate.
    foreach = None : bool | None,        # Group tensor operations.
    maximize = True : bool,              # Fixed by wrapper; False is rejected.
    capturable = False : bool,           # Allow CUDA graph capture.
    backprop_through_updates = False : bool, # Allow backward through Adam updates.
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

`backprop_through_updates` — **backpropagation through optimizer updates**:

```text
Given an already-computed gradient g, tracked by autograd:
False -> later CI.backward() cannot reach g through Adam.
True  -> later CI.backward() can compute dCI_later/dg through Adam.
```

Maps to PyTorch's `differentiable`. The wrapper computes CI gradients once, using
`create_graph=True` in this mode; native Adam consumes them without recomputation.
Parameter/moment copies preserve earlier steps. Current parameter references
change after each update; reacquire them with `model.getParams()`. The graph grows
with the rollout. After a later backward, call `detachUpdateGraph()` before the
next rollout. Normal mode updates the original parameter objects in place.

Current factory cases:

```text
Adam / Bee / PSO selector     -> corresponding subclass.
Missing or unknown selector  -> ValueError; no default selection.
Extra/typo key               -> Adam: ValueError. Bee/PSO: still copied unused.
Nested hyperparams={...}     -> Adam: ValueError; pass flat fields.
Non-dict/non-string selector -> outside contract; no dedicated type validation.
```

Adam also checks `optimizerType='Adam'` on direct construction. Its numeric
fields require finite real numbers (excluding bool); betas accepts a two-item
tuple/list and normalizes to a tuple. Wrong value types raise `TypeError`, bad
ranges/unknown keys raise `ValueError`. Tensor-valued hyperparameters are not
supported. `maximize` is fixed True: backpropagate CI directly, without negation.
The old config key `differentiable` is rejected; use `backprop_through_updates`.

Backprop mode rejects `foreach=True` and `fused=True`. On the installed PyTorch
2.0.1, capturable/fused=True requires real floating CUDA parameters; both fused
and foreach cannot be True. Bee/PSO validation and search-space setup are pending.

## Adam usage

Given your model and `computeCI(model)` callable:

```python
from optimizer import generateOptimizer

optimizer = generateOptimizer(
    model, {"optimizerType": "Adam", "lr": 0.001}, objective=computeCI,
)
history = optimizer.train(100, showProgress=True)
best_model = optimizer.getBestModel()
```

## Adam plotting

```text
PlotConfig = {
    update_every = 10 : int,             # Redraw interval in completed epochs; >= 1.
    gradient_every = 1 : int,            # Gradient sample interval; >= 1.
    ci_vs_epoch = True : bool,
    gradient_heatmap = True : bool,
    ci_vs_p = False : bool,
    p_vs_epoch = False : bool,
    gradient_mode = "magnitude" | "signed", # Default magnitude; signed needs real params.
    gradient_scale = "log" | "linear",    # Default log; signed/log is symmetric log.
    p_component = None : int | None,     # Required component index for tuple/vector p.
    display = True : bool               # False: render for export without showing a window.
}
```

```python
from optimizer import AdamPlotter

plotter = AdamPlotter(update_every=10, gradient_every=1)
optimizer = generateOptimizer(model, optimConfig, objective=computeCI,
                              graphingPolicy=plotter)
history = optimizer.train(100, showProgress=True)
```

- Redraw the first completed update, multiples of `update_every`, and the final
  state. Record CI every update and gradients every `gradient_every`; slower
  redraws do not discard data. One notebook display is updated in place without
  clearing the cell or tqdm. Repeated train calls continue the same run.
- Heatmap rows are scalar parameters flattened in `getParams()` order. Tensor
  names and `[start:stop)` ranges mark the rows. Colors show the gradient used
  for that update, before Adam's momentum/scaling. Actual weight motion also
  depends on learning rate, moments, and weight decay.
- Log/magnitude colors show absolute gradients. Computed zeros use the lowest
  color; unused (`None`) gradients are gray. Signed colors preserve sign.
- `plotter.gradientMatrix` is a detached CPU tensor `[parameter, sampled epoch]`.
  `gradientEpochs` identifies columns; `parameterInfo` gives names, shapes, and
  ranges. Sampling starts when attached; earlier gradients cannot be recreated.
  `gradient_every>1` reduces storage. `gradient_heatmap=False` avoids gradient copies.
- Optional p panels read `model.problemConfig['p']`; the objective must use that
  value. Tuple/vector p requires `p_component`. Training records retain their
  original p. A successful `refreshObjective()` also supplies the cached CI at
  the new p, so the monitor shows the change at the same epoch without another
  objective evaluation. Best-score lines break between objective versions.
- Passing the same plotter to a different optimizer starts a new monitoring run.
  Plot settings reject invalid intervals, non-bool toggles, and an empty panel
  selection. Missing p or an invalid component fails before training when p
  panels are enabled. Other optimizers use their own GraphingPolicy subclasses.

## Classes and fields

```text
Model(problemConfig)
    model          : underlying neural model
    problemConfig  : independent config copy
    labels         : encoded basis inputs
    params         : live parameter references, in fixed order
    num_parameters : total scalar parameter count
    nv             : RBM visible count, equal to encoded input width
    parameterModules : Torch module roots used for tracked parameter replacement
    parameterNames   : tensor names in getParams order (RBM supplies these)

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

    AdamOptimizer : owns native Adam and moments; also exposes:
        adam             : native torch.optim.Adam
        parameters       : current live tensors
        bestValue        : incumbent score, None until evaluated
        currentValue     : most recently scored live objective
        currentP         : p used for currentValue, copied without its graph
        objectiveVersion : objective-refresh counter, initially 0
        lastGradients    : gradients of the last successful update, or None
    BeeOptimizer  : owns sites, recruits, and their scores
    PSOOptimizer  : owns particles, velocities, and personal-best state
```

`generateOptimizer(model, optimConfig, ...)` returns the selected subclass and
accepts the same objective/policy keyword arguments shown above.
Construction does not evaluate the objective: the initial bestModel is an
unevaluated copy of the starting model. `objective=None` supplies no default CI.
Adam requires a Torch scalar whose `backward()` computes model-parameter gradients.

Objective and policies are held by reference. Config values must support
`deepcopy`. Adam rejects non-callable objective values other than None; policy methods are
not checked at construction. Adam requires unique, finite floating/complex leaf
tensors and enables their gradients. Backprop mode also requires replaceParams().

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

replaceParams(tensors) -> None
    Install matching tensor references in parameterModules, retaining their graphs.
    Unlike setParams, replace identities; used by backpropagation through updates.
```

Set/shift convert to Torch once using the first parameter's dtype/device.
Any input shape with the correct scalar count is accepted. The parameter list
must be nonempty with a common dtype/device. Wrong count or nonfinite values
raise `ValueError` before mutation. Updates preserve tensor objects and do not
record gradients. Use setParams for absolute swarm positions. replaceParams
validates count, uniqueness, shapes, dtype/device, and registered locations before
mutation; every selected alias is rebound. Each model type provides its own
parameterModules or its own replaceParams implementation.

## Optimizer methods

### `_step()` — implemented by each backend

Perform one update at a fixed objective. Common backend obligations:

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

Adam evaluates the objective twice per update: before backward and after the
native step. The callable must return a finite, real, zero-dimensional Torch
tensor connected to selected parameters, and manage its own model train/eval mode.
Normal mode uses `CI.backward(inputs=parameters)`; external leaf `.grad` fields
are untouched. Backprop mode retains the gradient calculation and marks even
constant gradients as tracked update inputs. Unused parameters are skipped;
all-unused/detached objectives and sparse gradients raise `RuntimeError`.

Adam returns the appended record (numeric values, plus scalar/tuple/None p):

```text
{epoch, objective_version, p, objective_before, objective, best_objective, loss}
loss = -objective                       # Post-update value, for analysis.
p = model.problemConfig.get("p")         # Detached snapshot before continuation runs.
```

The first step evaluates the current weights as the initial incumbent. Better
pre/post-update scores save an independent, graph-free snapshot; ties retain it.
No record/best update is published on failure. Native/post-score failures may
leave weights or moments advanced: no automatic rollback. Rebuild from
getBestModel()/updateOptimConfig if recovery is needed. External replacement or
reordering of parameter references raises RuntimeError before updating.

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
Adam snapshots have detached leaf parameters, with aliases to their copied model
preserved, so they work with a fresh optimizer even after tracked training.

### `refreshObjective()` — implemented by each backend

Rescore the live model, incumbent, and every retained population/personal-best
candidate used for comparisons. Reselect bestModel using those new scores;
never compare old-p and new-p scores. Return None without changing epoch,
appending history, rewriting earlier records, or invoking policies.

Adam rescoring uses the current model configuration/buffers for both candidates,
including p; incumbent weights are copied into that current context. Commit the
best model/score, currentValue/currentP, and increment objectiveVersion only after
both evaluations succeed. A tie retains incumbent weights. Keep current weights and Adam moments.
On failure the cached best/version stay unchanged; fix or restore the objective
and refresh again before continuing. Parameter structure must remain fixed.
Bee/PSO implementations remain pending.

### `detachUpdateGraph()` — Adam

Start a fresh backpropagation window without resetting weight/moment values,
native step count, epoch, history, best model, or objectiveVersion. Current
parameters become independent leaves and lastGradients becomes None. Normal
mode: no-op. Call after consuming a tracked rollout with a later backward.
When retaining a graph, do not modify its saved inputs (including p) in place;
use new input tensors. Native PyTorch second-derivative/numerical limits apply.

### `updateOptimConfig(config)`

Use a complete replacement config, including optimizerType; no merge.
Return a fresh optimizer from an independent best-model copy, with epoch zero
and empty history. Direct edits to optimConfig do not rebuild Adam; use this
method for reconfiguration. The old model/backend state remain independent. Objective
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

Both policies are optional. AdamPlotter implements the plot toggles and refresh
intervals above. Bounds and continuation triggers remain future policy settings. Detailed
history fields, tuning targets, FF/Schmidt construction, and channel integration
remain deferred. The legacy CITrainer stays separate from this interface.
