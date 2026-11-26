# Optimizer specification

`Model` represents the neural state. `Optimizer` controls optimization.
Continuation and graphing are separate policies passed to the optimizer.

**Status:** Adam, Bee, and PSO training/objective refresh, raw-basis RBM
construction, the shared lifecycle, AdamPlotter, and PSOPlotter are implemented.
Bee records retained sites and every evaluated candidate; PSO records the full
swarm each epoch. BeePlotter and continuation policies are pending.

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
These schemas give parameter defaults and meanings. All three backends validate
configs and fill defaults. Adam uses native `torch.optim.Adam`; Bee and PSO
implement their updates directly in Torch.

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
    shrink_factor = 0.2 : float,         # Fraction of radius removed after failure; [0, 1].
    initial_ngh = 1.0 : float,           # Initial neighborhood width / bound width; [0, 1].
    min_param_value = -10 : float,       # Inclusive lower bound on every parameter.
    max_param_value = 10 : float,        # Inclusive upper bound; > lower bound.
    init_spread = None : float | None,   # Initial-site half-width around model; >= 0.
    seed = None : int | None             # Private Torch RNG seed; 0 <= value < 2**64.
}

PSOHyperparams = {
    num_particles = 100 : int,           # Candidate weight vectors; >= 1.
    inertial_weight = 0.9 : float,        # Previous-velocity multiplier; >= 0.
    cognitive_coefficient = 1 : float,   # Pull toward personal best; >= 0.
    social_coefficient = 1 : float,      # Pull toward swarm best; >= 0.
    min_param_value = -10 : float,       # Inclusive lower bound on every weight.
    max_param_value = 10 : float,        # Inclusive upper bound; > lower bound.
    init_spread = None : float | None,  # Initial half-width about current weights; >= 0.
    max_velocity = None : float | None, # Absolute per-coordinate speed cap; >= 0.
    seed = None : int | None            # Local RNG seed; 0 <= value < 2**64.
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
Extra/typo key               -> ValueError for all backends.
Nested hyperparams={...}     -> ValueError; pass flat fields.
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
and foreach cannot be True.

PSO requires finite real numeric settings (excluding bool). Counts/seeds must be
Python ints. Wrong types raise TypeError; unknown keys/bad ranges raise ValueError.
Bounds must contain the starting weights and have finite width, representable in
the parameters' dtype. They constrain every update, not just initialization.
Coefficients may exceed 1; convergence is not guaranteed for arbitrary settings.

PSO initialization and boundary cases:

```text
Particle 0            -> exact current model weights.
init_spread=None      -> other particles uniform across the full weight bounds.
init_spread=s         -> uniform within [weight-s, weight+s] intersected with bounds.
Initial velocity     -> uniform +/- bound width, or +/- min(s, bound width).
max_velocity=None    -> no speed cap; positions still obey weight bounds.
max_velocity=v       -> clamp each velocity coordinate to [-v, v], including initialization.
Cross a weight bound -> clamp that coordinate and zero its outward velocity.
init_spread=0        -> identical initial weights and zero initial velocities.
max_velocity=0       -> positions stay fixed; evaluations/history still run.
seed=None            -> independent random seed, available as optimizer.seed.
```

PSO uses a private Torch RNG, preserving the global RNG stream. Parameters must
be unique, nonempty, finite real floating leaf tensors with common dtype/device
(CPU or CUDA). The model must expose getParams() and setParams(flat_position).
Parameter objects, requires_grad flags, and existing .grad values are preserved.
The objective must be deterministic/read-only and return a finite real scalar
(floating zero-dimensional Torch tensor or Python real number, excluding bool).
No backward or backpropagation through PSO updates is performed.

Bee settings use Python ints for counts/seeds and finite real scalars for other
numbers; bools, tensors, arrays, and unknown fields are rejected. Wrong types raise
`TypeError`; invalid ranges raise `ValueError`. Bounds apply to every selected
weight and bias and must contain the starting model. The model/parameter/objective
requirements listed above for PSO also apply to Bee. No NumPy conversion occurs.

Bee parameter behavior:

| Field | What it controls |
| --- | --- |
| `n_sites` | How many search centers survive each step. More sites distribute trials across more centers; they need not be far apart. |
| `n_elite_sites` | How many highest-CI sites receive `n_foragers_elite` trials. `0` means all sites use ordinary recruits; `n_sites` means all use elite recruits. |
| `n_foragers_site`, `n_foragers_elite` | Fresh candidates per ordinary/elite site, not persistent bees. Larger counts search that neighborhood more thoroughly and cost more CI calls. Both must be positive even if their category is unused; elite recruits may be fewer than ordinary recruits. |
| `n_scouts` | Additional candidates sampled uniformly across the full bounds each step, excluding sites/recruits. `0` disables regular scouting; abandonment can still perform global sampling. |
| `initial_ngh` | Fractional width of a new site's neighborhood. Its absolute radius is `initial_ngh * (upper-lower) / 2`. With bounds `[-10,10]`, `0.01` gives independent offsets in `[-0.1,0.1]` for every parameter. Candidates are then clipped to bounds. |
| `shrink_factor` | On failure, `radius *= 1-shrink_factor`: `0` keeps it fixed; `0.2` removes 20%; `1` reduces it to zero. A strict improvement resets the failure count but keeps the shrunken radius. |
| `stagnation_limit` | After this many consecutive failed local searches, the NEXT search restarts the site. Ties count as failures. A restart spends that site's recruit budget on global candidates, retains their best, assigns a new site ID, and resets radius/failures. `0` means every site search is a global restart. |
| `init_spread` | Initial sites only: `None` samples the full bounds; `s` samples `model +/- s` intersected with bounds. Site 0 always equals the supplied model. `0` duplicates its parameters across initial sites; later searches can still move. |
| `seed` | Reproduces this optimizer's candidate draws without consuming the global Torch RNG. `None` chooses a fresh seed, readable as `optimizer.seed`. |

`initial_ngh` and `init_spread` are separate: the former sets local-search radius;
the latter sets the initial distribution of site centers. For fixed settings,
each update evaluates `n_scouts + n_elite_sites*n_foragers_elite +
(n_sites-n_elite_sites)*n_foragers_site` candidates. Defaults cost 65 CI calls;
the first update adds 5 calls for the initial sites. Restarts reuse recruit
budgets. More recruits and more scouts both increase per-epoch work.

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

## Bee usage

```python
optimizer = generateOptimizer(
    model,
    {"optimizerType": "Bee", "n_sites": 5, "n_elite_sites": 1,
     "n_foragers_site": 10, "n_foragers_elite": 15, "n_scouts": 10,
     "initial_ngh": 0.01, "init_spread": 0.1, "seed": 7},
    objective=computeCI,
)
history = optimizer.train(100, showProgress=True)
best_model = optimizer.getBestModel()
site_ci = torch.stack([row["site_objectives"] for row in history])
trial_ci = torch.stack([row["evaluations"]["objectives"] for row in history])
# Sites are CI-ranked each epoch; use site_ids to follow a site's trajectory.
# trial_ci includes EVERY forager, restart candidate, and regular scout.
```

This is a usage example, not a tuned RBM configuration. Use your existing
`computeCI(model)` unchanged. `train()` provides the shared CI/epoch tqdm display.
Graphing/continuation policy hooks are available; a Bee-specific plotter is pending.

## PSO usage

```python
optimizer = generateOptimizer(
    model,
    {"optimizerType": "PSO", "num_particles": 40, "seed": 7,
     "init_spread": 0.1, "max_velocity": 0.05},
    objective=computeCI,
)
history = optimizer.train(100, showProgress=True)
best_model = optimizer.getBestModel()
particle_ci = torch.stack([row["particle_objectives"] for row in history])
# particle_ci[epoch_index, particle_index]; positions use those same particle IDs.
```

This is a usage example, not a tuned RBM configuration. The objective can use
`model.getState()` and the existing channel/CI code exactly as in the Adam demo.
CI is maximized directly. PSO's tensors stay in Torch; no NumPy conversion occurs.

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

## PSO plotting

```text
PSOPlotConfig = {
    update_every = 10 : int,            # Redraw interval in epochs; >= 1; final state always shown.
    ci_distribution = True : bool,     # CI histogram at each epoch, including every particle.
    particle_trajectories = False : bool, # Optional individual CI curves, preserving particle IDs.
    ci_bins = 60 : int,                 # Number of CI bins; >= 2.
    ci_limits = None : (float, float) | None, # Fixed CI display range, or all observed values.
    weight_bands = True : bool,         # Mean-weight colors and variance thickness.
    best_weight_background = False : bool, # Row background = best-so-far weight at each epoch.
    parameter_tensor = None : str | None, # Exact tensor name from optimizer.parameterInfo.
    parameter_range = None : (int, int) | None, # Global flat [start, stop) range.
    parameters_per_page = 24 : int | None, # Maximum visible scalars; >= 1. None shows all selected.
    parameter_page = 0 : int,           # Zero-based page within the filtered selection.
    weight_limits = None : (float, float) | None, # Mean-weight color range; None is symmetric auto.
    variance_limit = None : float | None, # Full-thickness variance; fixed > 0 or automatic.
    display = True : bool              # False: render/export without notebook or GUI output.
}
```

```python
from optimizer import PSOPlotter

pso_plotter = PSOPlotter(
    update_every=10, parameters_per_page=None, best_weight_background=True,
)
optimizer = generateOptimizer(model, psoConfig, objective=computeCI,
                              graphingPolicy=pso_plotter)
history = optimizer.train(100)

if pso_plotter.pageCount > 1:
    pso_plotter.setParameterPage(1)  # Redraw page 2; no training or CI evaluation.
pso_plotter.selectParameters(tensor="rbm_am.weights")  # Reset to page 0 of this tensor.
pso_plotter.selectParameters(parameter_range=(0, 12)) # Global coordinates, stop excluded.
```

- The main panel is **CI versus epoch**, in the distribution-over-time style:
  every particle contributes to that epoch's histogram. Darker blue means a larger
  fraction of the whole swarm in a CI bin. The best-so-far CI is the orange curve.
  CI fractions use a log color scale (linear for a one-particle swarm); empty bins
  are white. `ci_limits` can zoom the display; fractions are still divided by the
  whole swarm, not renormalized to the visible subset. Raw scores remain in history.
- The secondary panel uses one band per scalar parameter. Blue/white/red encodes
  its mean weight; vertical thickness is linear in its variance across particles
  (denominator N). A thin baseline keeps zero-variance weights visible. Labels give
  global index, tensor name, and local flat index. The legend gives variance values.
- `best_weight_background=True` colors the row behind each band with that
  parameter's weight in the best-so-far model at each epoch. The band still shows
  the swarm mean/variance. Both colors use the same scale; automatic limits include
  both sets of weights. Outlines keep bands visible when the colors agree. False
  keeps the plain background. This flag has no effect when weight_bands=False.
  Data comes from recorded best_position, including historical incumbents and
  objective refreshes; the final best model is not painted over earlier epochs.
  A new plotter can attach to existing optimizer history without retraining.
- Tensor and global-range filters are intersected before paging. Page numbers are
  zero-based. `parameters_per_page=None` disables paging: show every selected
  parameter on page 0, with pageCount=1 after binding. With no tensor/range filter,
  this includes all weights and biases. Other page numbers raise ValueError.
  Positive integer page sizes retain paging. Unknown tensor names, out-of-model
  ranges, empty intersections, or
  invalid pages raise ValueError. Initial filters are checked before train updates;
  an invalid later selection leaves the previous view unchanged.
- Automatic weight/variance scales use all recorded epochs and all parameters in
  the filtered selection, including hidden pages. Redraws can expand these scales;
  every displayed epoch uses the same scale. Explicit `weight_limits` and
  `variance_limit` keep scales fixed. Variance above a fixed limit uses full width;
  raw variance is retained. Paging alone does not rescale the data.
- The plotter draws the first update, multiples of `update_every`, and the final
  state. It retains every recorded epoch and can attach after training. Direct
  step() calls follow the same interval; finish(optimizer) flushes an off-interval
  final frame. Repeated train calls reuse data/figure; a new optimizer resets data.
- `records` holds independent CPU plotting snapshots, including initial and
  objective-refresh events. At a refresh epoch, density/bands use the latest
  context; both original and refreshed scores remain in records. Best/particle
  curves break between objective versions, with the new p marked on the plot.
  `ciDensity[epoch_row, bin]`, `ciEpochs`, and `ciBinEdges` describe the last rendered
  histogram. `visibleParameters` and `pageCount` describe the current weight view.
- No extra CI evaluations, backward calls, or optimizer mutations occur. One
  notebook display id is updated in place without clearing tqdm or cell output.
  CI/trajectory/band toggles require bool, with at least one enabled. Numeric plot
  limits must be finite and ordered. Wrong types raise TypeError; bad integer
  settings/ranges raise ValueError. Matplotlib is imported only when attaching.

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
    BeeOptimizer  : owns retained sites and all evaluated candidate records:
        positions : independent [S, D] tensor on the model device
        siteValues : independent [S] CPU float64 scores, initially None
        siteIds : independent [S] CPU int64 identities; row order is CI rank
        neighborhoodRadii : independent [S] CPU float64 absolute half-widths
        stagnationCounts : independent [S] CPU int64 failed-search counts
        bestPosition/bestValue : incumbent flat weights/score, initially weights/None
        currentValue/currentP : best current-site score and its detached p
        objectiveVersion : objective-refresh counter, initially 0
        parameterInfo : tensor names/shapes and flat [start, stop) ranges
        initialRadius/seed : absolute starting half-width / actual private RNG seed
        initialState : scored sites before the first search, initially None
        refreshHistory : separate successful refresh snapshots, initially []
        totalEvaluations : objective calls in committed events, initially 0
    PSOOptimizer  : owns the Torch swarm; exposes:
        positions/velocities/personalBestPositions : [N, D] tensors on model device
        particleValues/personalBestValues : [N] CPU float64 scores, initially None
        bestPosition/bestValue : best-so-far flat weights/score, initially weights/None
        currentValue/currentP : best current-particle score and its detached p
        objectiveVersion : objective-refresh counter, initially 0
        parameterInfo : tensor names/shapes and flat [start, stop) ranges
        seed : actual seed of the private Torch RNG
        initialState : initial scored swarm before its first move, initially None
        refreshHistory : separate successful objective-refresh snapshots, initially []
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

Bee searches each ranked site's neighborhood, or restarts it when its failure
count has reached `stagnation_limit`. It then combines the resulting site centers
with fresh global scouts, stable-sorts by decreasing CI, and retains `n_sites`.
Forager improvements preserve site identity; restarts/scouts create new IDs.
Ties keep an existing center/incumbent; equal-ranked candidates retain their
previous order, with retained centers ahead of regular scouts.

`_step()` explicitly maintains an independent bestModel from initialization and
all subsequent search results. Abandonment may lower the best CURRENT site score;
it cannot lower the historical best at the same objective. The live model ends at
the best current site. No objective evaluation occurs at construction or train(0).

Bee returns/appends one record per update. With S sites, D scalar parameters,
and T evaluations in that record:

```text
Metadata/scalars:
    epoch/event/objective_version/p : step index, event kind, objective version, copied p
    objective_before : starting-model CI on first scoring, otherwise best pre-search site CI
    objective/best_objective/loss : best current site / historical incumbent / -objective
    best_site : 0 (CI-ranked site index, not identity)
    objective_mean/objective_std : retained-site score statistics, denominator S
    objective_evaluations : T new objective calls represented by evaluations
    total_evaluations : cumulative calls in successful initial/update/refresh events

Retained population (detached CPU tensors):
    positions [S,D]                 site_objectives [S]
    site_ids [S]                    elite_mask [S] (for the NEXT search)
    neighborhood_radii [S]          stagnation_counts [S]
    best_position [D]               parameter_mean/parameter_variance [D]
    restarted_site_ids [R] : OLD IDs abandoned this step, even if replacements lose selection

Every evaluated candidate, including discarded candidates:
    evaluations = {
        positions [T,D], objectives [T],
        kinds : tuple[str, ...],
        site_ids [T], parent_site_ids [T]
    }
    kind=initial  : initial sites, each with its own ID; parent=-1
    kind=forager  : local trial; site ID and parent ID equal the retained site's ID
    kind=restart  : global trial replacing an abandoned site; new site ID, OLD parent ID
                   (all trials in one restart group share the replacement ID)
    kind=scout    : regular global candidate; unique new site ID, parent=-1
    kind=site     : existing-site rescore during refresh; same ID, parent=-1
    kind=incumbent: incumbent rescore during refresh; site ID=-1, parent=-1
```

Population statistics use retained sites only, including all weights AND biases.
Use `evaluations` for the full distribution of attempted models. Sites are ranked;
IDs persist through local improvements but end on abandonment or displacement.
A candidate's site ID does not guarantee that it survived selection. Parameter
order follows getParams(), each tensor flattened row-major; parameterInfo names
its ranges. Every snapshot owns its tensor storage, independent of future changes.
Full trial history uses storage proportional to epochs*T*D.

First-update scoring is retained in `initialState` at epoch 0; those CI calls are
not duplicated in the update record's evaluations. Following a successful refresh
before training, initialState uses cached scores and has T=0. `totalEvaluations`
includes successful refresh calls; failed attempts publish no records/counters.
History is in memory: the optimizer performs no automatic disk writes.

Bee evaluation/snapshot failures restore live weights and the private RNG and
leave sites, IDs, bestModel, epoch, and logs unchanged. Objective-side changes to
config/buffers/external state are outside rollback. Do not mutate optimizer-owned
bestPosition/config or replace model parameter references during a run; rebuild
with updateOptimConfig() when changing hyperparameters.

PSO uses synchronous global-best updates. Every particle moves using the SAME
previous global best:

```text
velocity = inertia*velocity
         + cognitive*r1*(personal_best - position)
         + social*r2*(global_best - position)
position = position + velocity
```

The two random terms are independent per particle/coordinate. Apply the speed
cap and weight-bound rules above. First step scores N initial particles before
moving and N particles afterward; later steps score only the N moved particles.
Personal/global bests change only on strict improvement. The live model is the
best current member; bestModel may retain a better candidate from an earlier
step. Construction and train(0) do not evaluate the objective.

PSO returns/appends one record per completed update. Let N be swarm size and D
the total number of scalar parameters:

```text
Scalar/metadata fields:
    epoch/event/objective_version/p : completed step, 'update', objective version, original p
    objective_before               : live score before the move (starting-model score on first step)
    objective/best_objective        : best CURRENT particle / best-so-far candidate
    loss/best_particle             : -objective / current argmax particle index
    objective_mean/objective_std   : population CI mean/std (denominator N)

Detached CPU tensor fields:
    positions/velocities/personal_best_positions : [N, D]
    particle_objectives/personal_best_objectives : [N]
    best_position                              : [D]
    parameter_mean/parameter_variance           : [D], variance denominator N
```

Particle rows keep their identities; they are never sorted by CI. Flattening
follows getParams() order and each tensor's row-major order. parameterInfo maps
flat coordinates back to named tensor ranges. initialState uses this same schema
with event='initial' before the first move. Every snapshot owns its data, so later
steps cannot rewrite earlier records. Full weight/velocity/personal-best histories
require storage proportional to epochs*N*D; recording is independent of plotting.

On a PSO evaluation/arithmetic/snapshot failure, restore live weights and the local
RNG; do not commit swarm caches, bestModel, initialState, epoch, or history. Fix
the objective and retry. Objective-side mutations to buffers/config/external state
are outside this rollback. External parameter replacement/reordering/shape/dtype/
device changes raise RuntimeError before scoring. Do not edit optimizer-owned
swarm tensors or reseed it by modifying the live weights; rebuild when needed.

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
- `showProgress=True` shows one tqdm bar independently of graphing; False is silent.
  The flag is truth-tested. The counter is cumulative Epoch/target, including prior
  train calls. Show elapsed/remaining time, CI=currentValue, bestCI=bestValue, and
  p=currentP when available. Missing/unevaluated fields are omitted. Scores come
  from backend caches after policy hooks; progress never reevaluates CI.
- Redraw at most every 0.2 seconds during training; closing flushes the final count
  and scores. `CI`/`bestCI` are display labels for the supplied scalar objective.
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

PSO scores all N current positions, N personal-best positions, and the incumbent
in the current model context (2*N+1 calls). Reselect memories with strict
improvement, preserving them on ties. Keep positions, velocities, particle IDs,
epoch, initialState, and training history; leave the live model at the best
current particle. Commit all caches/currentValue/currentP and increment
objectiveVersion only after success. Append one event='refresh' record to the
separate refreshHistory, including the new p and all rescored particle values.
No RNG draws or optimization update occur. This also works before the first step.
On failure restore live weights, keep caches/version/logs unchanged, then fix or
restore the objective and refresh again before training.

Bee rescoring evaluates S retained sites and the incumbent (S+1 calls), reranks
sites, and reselects the incumbent with strict improvement. Copy bestModel from
the current model context and selected weights; do not restore old p/Kraus context.
Preserve each site's position, ID, radius, and failure count, along with RNG,
epoch, initialState, and training history. Rank changes can change elite status.
Leave the live model at the best new-context site; increment objectiveVersion and
append one separate refreshHistory record with every rescore and the new p.
Also works before the first step. Failed rescoring/copying restores live weights
and leaves caches, counters, incumbent, and logs unchanged; fix/restore and refresh
successfully before resuming. No RNG draws, backward, policies, or search occurs.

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
and empty history. Use this method for reconfiguration; direct edits to optimConfig
do not rebuild construction-time state and are unsupported. The old model/backend
state remain independent. Objective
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

Both policies are optional. AdamPlotter and PSOPlotter implement the plot toggles
and refresh intervals above. Continuation rules, tuning targets, FF/Schmidt
construction, and channel integration remain deferred. The legacy CITrainer stays
separate from this interface.
