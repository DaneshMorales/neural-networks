# Optimizer specification

`Model` represents the neural state. `Optimizer` controls optimization.
Continuation and graphing are separate policies passed to the optimizer.

**Status:** Adam, Bee, and PSO training/objective refresh, raw-basis RBM
construction, the shared lifecycle, AdamPlotter, BeePlotter, and PSOPlotter are implemented.
Bee records retained sites and every evaluated candidate; PSO records the full
swarm each epoch. Continuation policies are pending.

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
configs and fill defaults. Adam uses native `torch.optim.Adam`; PSO delegates
movement and personal/global best updates to `torch_pso.ParticleSwarmOptimizer`
(tested with [torch-pso 1.2.1](https://pypi.org/project/torch-pso/1.2.1/)).
Bee delegates its search to `bees_algorithm.BeesAlgorithm`, tested with
[bees-algorithm 2.0.0](https://pypi.org/project/bees-algorithm/2.0.0/).
Install it in the notebook's Python environment with
`python -m pip install bees-algorithm==2.0.0`.
Install the PSO dependency in the notebook's Python environment with
`python -m pip install torch-pso==1.2.1`.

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
    init_spread = None : float | None,   # Initial-scout half-width around model; >= 0.
    seed = None : int | None             # Private native NumPy RNG seed; 0 <= value < 2**64.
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

Bee's count/recruitment/shrinking fields are validated by `BeesParameters` in
strict mode; invalid native settings raise `ValidationError` (a `ValueError`).
The wrapper validates its scalar bounds, `initial_ngh`, `init_spread`, seed, and
unknown keys with `TypeError`/`ValueError`. Bounds cover every weight and bias
and must contain the supplied model. The model/objective requirements above
for PSO also apply to Bee.
Scalar bounds and `initial_ngh` are repeated over parameter coordinates to
construct the native `SearchSpace`; `seed` goes to `BeesAlgorithm`.

The library searches in NumPy. Each objective batch converts its positions
directly to Torch on the model's dtype/device, calls `model.setParams(position)`,
and evaluates `objective(model)`. Model parameters are not converted to NumPy
and back on each trial. The initial model is exported once to seed an initial scout.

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
| `init_spread` | Initial scouts only: `None` uses full bounds; `s` uses `model +/- s` intersected with bounds. The first scout equals the supplied model. The library selects the best `n_sites` scouts, so retained site 0 need not be that model. `0` duplicates the model across initial scouts; later searches can still move. |
| `seed` | Reproduces native candidate draws without consuming global NumPy or Torch RNG streams. `None` selects a fresh seed exposed as `optimizer.seed`. Old seeds do not reproduce the former handwritten search. |

`initial_ngh` and `init_spread` are separate: the former sets local-search radius;
the latter sets the initial scout distribution. For fixed settings,
each update evaluates `n_scouts + n_elite_sites*n_foragers_elite +
(n_sites-n_elite_sites)*n_foragers_site` candidates. Defaults cost 65 CI calls;
the first update adds 65 calls for native initialization (130 total). Restarts reuse recruit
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
Graphing/continuation policy hooks are available; BeePlotter is documented below.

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
    ci_vs_p = False : bool,             # Best CI at each p; explicit before/after p changes.
    p_vs_epoch = False : bool,          # Recorded p schedule, including same-epoch changes.
    zoomed_in = False : bool,           # Thin near-zero copy below each enabled CI plot.
    zoom_ci_limits = (-1e-5, 1e-5) : (float, float), # Finite ordered CI range containing zero.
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

## Continuation plots: Adam, PSO and Bees

All three plotters accept the same optional settings:

```python
ci_vs_p=True, p_vs_epoch=True, p_component=None
```

Both panels default to False and use `update_every`. Scalar p needs no component;
tuple/vector p requires a valid zero-based `p_component`. Missing/invalid p fails
before training when a p panel is enabled. Plotting never evaluates CI.

- **CI vs p:** blue segments show best-CI progress at a fixed p/objective version.
  Orange dashed links join recorded before/after scores at a p-change epoch;
  open circles mark the old score and triangles mark the rescored new score.
  A star marks the latest best CI at its current p. Best scores belong to their
  own p; no global maximum is carried across different problem configurations.
  Negative best-CI observations use **x** instead of circular/triangle/star
  markers, including before/after p changes and the latest best. Population
  markers keep their existing shapes and colors.
- **Population samples:** PSO includes every recorded particle score; Bees include
  every recorded forager, scout and restart trial. Each sample keeps its original
  p. Refreshed populations use their newly evaluated scores. Bee markers retain
  their site colors. These samples are shown whenever `ci_vs_p=True`, independently
  of the epoch-panel `ci_distribution` toggle. `ci_limits` applies to both swarm CI panels.
- **p vs epoch:** a step curve shows the actual p schedule, including multiple
  changes at one epoch. Orange markers identify changes. A hollow red circle
  marks the **highest observed p with best CI > 0**. Ties use its last positive
  observation; exactly zero is excluded. If all recorded CI is nonpositive,
  no red circle is drawn. This marks an observed threshold, not an extrapolation.

Every CI plot has an opaque horizontal line at CI=0, including Bee candles.
Automatic overview limits include zero; explicit `ci_limits` remain authoritative.

```python
zoomed_in=True, zoom_ci_limits=(-1e-5, 1e-5)
```

`zoomed_in` defaults to False. True adds a thin strip below each enabled main
CI-vs-epoch/CI-vs-p panel, sharing its x axis. It renders the **same observations,
colors, markers, curves and histogram bins**, with only the CI range changed.
The default window is ±1e-5 bits; choose `zoom_ci_limits` to adjust it. The pair
must be finite, ordered, and include zero (an endpoint may be zero). The strip's
range is independent of overview `ci_limits`. Legends and long vertical p labels
stay in the overview. No extra CI calls or training steps occur. Disabled CI
panels stay disabled; candle/weight/gradient panels do not get additional strips.
Zoom axes are `ci_vs_epoch_zoom` (Adam) / `ci_zoom` (PSO/Bee), and `ci_vs_p_zoom`.

`plotter.pRecords` contains the best-CI points used by both panels: `epoch`, `p`,
`best_objective`, `objective_version`, and `event` (`initial`, `update`, `refresh`).
It merges backend records with saved continuation summaries, so attaching after
training recovers earlier policy-driven p changes, including Adam's post-change
best scores. Derivation refreshes on redraw; source records collect every update.
Without a recorded before/after pair, a new p stage starts without an invented
transition. Repeated p values keep their chronological observations; epochs are
not pooled into histogram columns. Both panels update in the monitor's existing
figure beside tqdm.

## Bee plotting

```text
BeePlotConfig = {
    update_every = 10 : int,             # Redraw interval; >= 1; first/final states also draw.
    ci_distribution = True : bool,      # Show all evaluated candidates, not just winning sites.
    site_trajectories = True : bool,     # Retained-site CI curves, colored by site identity.
    ci_style = "points" | "density",      # Default "points": each marker uses its own site's color.
    ci_bins = 60 : int,                  # Histogram bins; >= 2.
    ci_limits = None : (float, float) | None, # Fixed (low, high) CI limits; otherwise automatic.
    ci_vs_p = False : bool,             # All candidate CI at its own p, with best-CI/p-change trace.
    p_vs_epoch = False : bool,          # Recorded p schedule.
    p_component = None : int | None,    # Component index for tuple/vector p; scalar needs none.
    zoomed_in = False : bool,           # Thin near-zero strips below enabled main CI panels.
    zoom_ci_limits = (-1e-5, 1e-5) : (float, float), # Ordered, finite, includes zero.
    weight_bands = True : bool,          # Mean-weight color / variance thickness panel.
    best_weight_background = True : bool, # Row colors from historical best_position.
    weight_population = "candidates" | "sites", # Default "candidates"; explained below.
    parameter_tensor = None : str | None, # Exact tensor name; None includes all tensors.
    parameter_range = None : (int, int) | None, # GLOBAL flat [start, stop) range.
    parameters_per_page = 24 : int | None, # Positive page size; None shows ALL selected coordinates.
    parameter_page = 0 : int,            # Zero-based; only 0 allowed with None page size.
    weight_limits = None : (float, float) | None, # Shared mean/best color limits, or auto symmetric.
    variance_limit = None : float | None, # Full-thickness variance; fixed > 0 or automatic.
    site_candles = True : bool,          # Third section: persistent site-lineage candle histories.
    candle_every = 10 : int,             # First/last and epochs divisible by this interval; >= 1.
    candle_points = True : bool,         # Show every forager score behind each displayed candle.
    candle_site_ids = None : list[int] | tuple[int, ...] | None, # Lineage anchors; None = initial roots.
    candle_sites_per_page = None : int | None, # None shows ALL lineages; positive int enables paging.
    candle_page = 0 : int,               # Zero-based; only 0 when candle_sites_per_page=None.
    site_distances = False : bool,       # D: current retained-site RMS distance matrix.
    site_radii = False : bool,           # D: radius versus epoch below the matrix; keeps retired sites.
    display = True : bool               # False renders/exports without notebook/GUI output.
}
```

```python
from optimizer import BeePlotter

bee_plotter = BeePlotter(
    update_every=10, parameters_per_page=None, site_candles=True, candle_every=10,
    site_distances=True, site_radii=True,
)
optimizer = generateOptimizer(model, beeConfig, objective=computeCI,
                              graphingPolicy=bee_plotter)
history = optimizer.train(100)

# Also works on an existing BeeOptimizer, without training or evaluating CI:
# optimizer.graphingPolicy = bee_plotter
# bee_plotter.start(optimizer)

bee_plotter.selectSites([0, 1])  # Show these lineages, including all replacements.
bee_plotter.selectSites()        # Restore the histories rooted in every initial site.
bee_plotter.selectParameters(tensor="rbm_am.hidden_bias")
bee_plotter.selectParameters()   # Restore all selected weights AND biases.
```

Panel meanings:

- **Whole-swarm CI:** `ci_style="points"` (default) draws EVERY candidate at its
  own epoch/CI coordinate in its site's color. Foragers inherit the parent site's
  ID; all candidates in a restart group use the replacement site's new ID; global
  scouts use their assigned IDs, even if discarded. Colors match site-center
  curves and candles and do not change when sites change CI rank.
  `ci_style="density"` restores the blue histogram: intensity is the fraction of
  that update's candidates in each CI bin, with logarithmic color normalization.
  Empty bins are white. The density colorbar is shown only in density mode.
  Histogram statistics (`ciDensity`/`ciBinEdges`/`ciEpochs`) remain available in
  point mode too. Initial scoring has S candidates; later updates have the recruit/scout budget.
  Each column uses its OWN count, so changing sample count does not distort fractions.
  Fixed CI limits hide outside values without renormalizing the visible subset.
  Colored curves follow retained site IDs through rank changes; missing/dead sites
  create gaps. The dashed best curve is the historical incumbent. Legend labels
  identify currently retained sites. Site colors are reused consistently in candles.
  R markers indicate recorded restarts; S markers indicate scout replacements.
  These event markers occupy a strip at the top of the axes, not a CI measurement.
- **Weights:** `weight_population="candidates"` computes mean and population
  variance across every model evaluated during that update, including scouts and
  restart trials. `"sites"` uses the retained search centers instead. Each parameter
  row uses the same mean/variance/best encoding as PSO: diverging color for mean,
  linear band thickness for variance, optional background from the incumbent at
  that epoch. Mean and background share ONE color scale. Zero variance is a thin
  line; explicit variance_limit caps thickness without changing recorded values.
  Automatic scales cover all filtered coordinates, including hidden pages.
- **Candles (A):** each panel is a persistent search history rooted in one
  initial site. It keeps ALL earlier site segments when that site is replaced.
  A new member gets its own color in the SAME panel; the initial site's foragers
  remain visible even if a scout replaced it during the first update.
  Each box still summarizes ONE site's local foragers in ONE update:
  box=25th-75th percentiles, bar=median, diamond=mean, whiskers=min/max, faint
  points=individual scores. The dashed center segments include the initial center,
  local improvements, final local searches before displacement, and scored replacement
  centers. Segments do not interpolate across different site IDs or p versions.
  R marks a restart at its actual epoch. S marks a replacement by a global scout.
  Initial/scout/restart/refresh scores never become local-forager candles; an event
  can therefore have a center marker without a local candle at that epoch.
  Candle limits cover the full displayed lineages unless ci_limits is fixed.
  Panels use up to three columns.
- **Site geometry (D):** `site_distances=True` shows the latest retained centers'
  distance matrix. Each entry is `sqrt(mean((weights_i - weights_j)**2))`, using
  ALL flattened model parameters, including biases. Parameter filters/pages and
  candle selection do not change this calculation. Rows/columns follow initial
  lineage order, with current site IDs and matching identity colors, so a CI-rank
  change does not shuffle them. Zero means identical parameters; the diagonal is
  zero. The color scale covers all recorded distances in this run, rather than
  resetting at each redraw. Entries are labeled numerically for up to 12 sites.
  `site_radii=True` adds a compact radius-versus-epoch plot beneath the matrix.
  The radius is the optimizer's recorded per-coordinate neighborhood half-width
  in parameter units, before clipping the search box to the parameter bounds.
  It is NOT a CI variance or center-distance measurement. Each site has its own
  colored step curve; retired sites stay visible, and R/S mark restart/scout
  replacement epochs. The legend names current sites. Positive radii use a log
  axis; if any recorded radius is zero, the labeled axis uses a linear scale so
  zeros remain visible. These two panels are independent and disabled by default
  in BeePlotter; the Playground demo enables both. They share `update_every`.

Timing and selection cases:

```text
update_every=k       -> redraw on epoch 1, multiples of k, and final state; collect EVERY epoch.
candle_every=k       -> show EACH member's first/last local update and epochs divisible by k.
                        Each candle uses only that update: no pooling across time.
candle_site_ids=None -> stable panels rooted in the initial site IDs; retain all replacements.
candle_sites_per_page=None -> show ALL selected lineages together on page 0.
Explicit IDs         -> nonempty distinct nonnegative Python ints; display in supplied order.
Known member ID      -> show its entire lineage, including ancestors and later replacements.
Future/unused ID     -> show "No local forager samples yet" until a search history is known.
selectSites(..., page=j) -> redraw the requested site page; no training or objective evaluation.
parameters_per_page=None -> show every filtered weight and bias on page 0.
Bad page/name/range  -> reject without changing the previous view.
```

The monitor copies plot-only CPU data into `records`; it does not retain an
additional full candidate-weight history. `candidate_objectives` holds the scored
population, and `candidate_site_ids` pairs each score with its own identity; `site_ids`/`site_objectives` hold retained centers; `foragers` maps parent
IDs to local CI samples; parameter_mean/variance follow weight_population.
`restart_links` retains each restart group's old/new IDs and its winning CI.
`candleData[id]` exposes every local update's site ID, raw scores, sample count,
quartiles, mean, extrema, center, epoch, p, and objective version.
`siteLineages[root]` lists ALL chronological member IDs; `siteToLineage[id]` gives
that site's root. These derived histories and event lists refresh on redraw;
records still collect every epoch independently of the redraw interval. `lineageEvents` contains epoch/p/version, lineage_id,
old_site_id/new_site_id, old_ci/new_ci, kind, relationship, and retained status.
`candleArtists[anchor]` exposes the last-rendered candle objects plus the site_ids
and epochs corresponding to its boxes. `axes` contains `ci`, `weight_bands`,
`site_distances`, `site_radii`, and a `site_candles` mapping from displayed anchor
ID to axis when those panels are on. With geometry enabled, every `records` entry
also stores `site_distances` [S,S] and/or `neighborhood_radii` [S], in that row's
`site_ids` order. No additional full position history is copied. `siteDistances`
and `distanceSiteIds` expose the last-rendered matrix and its displayed ID order;
`radiusData[id]` retains each site's epoch/p/objective_version/radius points.
These derived geometry fields refresh on redraw; raw records collect every epoch.
By default anchors are the initial root IDs; they never switch to the latest site IDs.
`ciDensity`, `ciBinEdges`, `ciEpochs`, parameterInfo, visibleParameters, pageCount,
visibleSites, sitePageCount, weightLimits, varianceLimit, figure, and renderCount
are available for inspection. Disabled weight/candle panels skip their data copies.

Restart links follow the actual parent IDs stored by the optimizer. A global
scout is independently sampled and has no search parent. When several scouts
replace sites at once, incoming scout IDs fill vacant display histories in
ascending root/new-site ID order. Such events explicitly use
`kind="scout_replacement", relationship="display_slot"`; they do not claim that
the scout inherited the old site's weights. Restart events use
`kind="restart", relationship="restart_parent"`. If a restart's winner is discarded
by a scout in the same update, BOTH events and the intermediate member remain in
the lineage. An objective refresh changes CI/rank without creating either event.
The reconstruction in `bee_lineage.py` reads existing saved history; it performs
no optimizer update or objective evaluation.

After an objective refresh, only retained sites have fresh candidate CI. The
latest density/weight column uses those rescored sites, excluding the separate
incumbent rescore. A cached initialState after pre-training refresh also uses site
scores. Old update records remain available. CI and candle-center curves break
between objective versions; the main panel marks the new p. Old-p trial values
are never displayed as though rescored at the new p. Candles retain their own
update's recorded p/version and do not treat a refresh as an optimization step.

The figure uses one notebook display ID alongside tqdm. Repeated train() calls,
parameter/site selections, and attaching existing history reuse the same monitor.
A different optimizer resets its plotting data. Panel toggles require bool;
intervals/pages require Python ints excluding bool; IDs and limits are validated.
Invalid types/ranges raise TypeError/ValueError; model-dependent parameter filters
and page bounds are checked before the first training update. At least one panel
must be enabled. Plotting performs no objective call, backward, optimizer update,
or random sampling.

## PSO plotting

```text
PSOPlotConfig = {
    update_every = 10 : int,            # Redraw interval in epochs; >= 1; final state always shown.
    ci_distribution = True : bool,     # CI histogram at each epoch, including every particle.
    particle_trajectories = False : bool, # Optional individual CI curves, preserving particle IDs.
    ci_bins = 60 : int,                 # Number of CI bins; >= 2.
    ci_limits = None : (float, float) | None, # Fixed CI display range, or all observed values.
    ci_vs_p = False : bool,            # Every particle CI at its own p, plus best-CI/p-change trace.
    p_vs_epoch = False : bool,         # Recorded p schedule.
    p_component = None : int | None,   # Component index for tuple/vector p; scalar needs none.
    zoomed_in = False : bool,          # Thin near-zero strips below enabled CI panels.
    zoom_ci_limits = (-1e-5, 1e-5) : (float, float), # Ordered, finite, includes zero.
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
    continuationHistory : short initial/update/p_step summaries for continuation
    pHistory       : successful p changes, including predicted/actual CI
    pGradientEvaluations : extra objective calls used for fixed-weight dCI/dp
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
    BeeOptimizer  : wraps bees_algorithm and records evaluated candidates:
        bees : native BeesAlgorithm, initially None; constructed on first evaluation
        positions : independent [S, D] tensor on model device, initially None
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
    PSOOptimizer  : wraps torch_pso; exposes:
        pso : native ParticleSwarmOptimizer, attached to the model's parameters
        positions/velocities/personalBestPositions : independent [N, D] readouts on model device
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

Bee calls `bees.step()` once per optimizer update. The library searches each
ranked site's neighborhood, or restarts it when its failure
count has reached `stagnation_limit`. It then combines the resulting site centers
with fresh global scouts, stable-sorts by decreasing CI, and retains `n_sites`.
Forager improvements preserve site identity; restarts/scouts create new IDs.
Ties keep an existing center/incumbent; equal-ranked candidates retain their
previous order, with retained centers ahead of regular scouts.

The wrapper's two observation hooks call the native local/global searches
unchanged and retain their results for site IDs and restart ancestry. They do
not implement recruitment, sampling, shrinking, abandonment, or selection.
The objective callback records every evaluated candidate, including discarded
scouts and restart trials. The adapter uses 2.0.0's native site fields for
geometry, identity tracking, and continuation rescoring.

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
    kind=initial  : all initial scouts; retained sites get IDs 0..S-1;
                    unretained initial scouts use ID=-1; parent=-1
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
Unretained initial scouts are gray in the CI plots. They remain included in
the population distribution and candidate-weight statistics.

Bee evaluation/snapshot failures restore native search state, live weights, and
the private NumPy RNG, and
leave sites, IDs, bestModel, epoch, and logs unchanged. Objective-side changes to
config/buffers/external state are outside rollback. Do not mutate optimizer-owned
bestPosition/config or replace model parameter references during a run; rebuild
with updateOptimConfig() when changing hyperparameters.

PSO calls `pso.step(closure)` with `loss=-CI`. The library updates particles
sequentially: a later particle can use an improved global best found earlier
in the same epoch. The library computes:

```text
velocity = inertia*velocity
         + cognitive*r1*(personal_best - position)
         + social*r2*(global_best - position)
position = position + velocity
```

The two random terms are independent per particle/coordinate. Before scoring
each native move, the wrapper applies the speed cap and weight-bound rules
above; torch_pso itself only uses bounds during initialization. The wrapper
also preserves starting-model inclusion, init_spread, and the private RNG.
Seeds reproduce this library implementation; they do not reproduce trajectories
from the former handwritten implementation. First step scores N initial particles
before moving and N particles afterward; later steps score only the N moved particles.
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

On a PSO evaluation/arithmetic/snapshot failure, restore native particle/memory
state, live weights, and the local RNG; do not commit swarm caches, bestModel,
initialState, epoch, or history. Fix
the objective and retry. Objective-side mutations to buffers/config/external state
are outside this rollback. External parameter replacement/reordering/shape/dtype/
device changes raise RuntimeError before scoring. Published swarm readouts are
copies; editing them does not move native particles. Do not edit native state
or reseed it by modifying the live weights; rebuild when needed.

### `step()` — shared lifecycle

```text
_step() -> epoch += 1 -> continuation.checkIf_step(summaries) -> updateP if Δp > 0 -> graphing.afterStep()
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
in the current model context (2*N+1 calls). Reselect native memories with strict
improvement, preserving them on ties. Normal updates leave memory selection to
the library; refresh rescores those memories when p changes.
Keep positions, velocities, particle IDs,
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
Before the first step, refresh initializes the library at current p using one
native scout budget; later training uses those cached scores. After
initialization, refresh updates the native score memories and uses the library's
ranking without performing a search step. Failed rescoring/copying restores live weights
and leaves caches, counters, incumbent, and logs unchanged; fix/restore and refresh
successfully before resuming. For an existing population, refresh makes no RNG
draws, backward calls, policy calls, or search steps.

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
ContinuationPolicy.checkIf_step(history) -> float
    Read short ContinuationSummary records and return a nonnegative p increment.
    The optimizer applies it through updateP(), refreshes scores, and logs the change.
    No policy (or a zero increment) leaves p unchanged.

GraphingPolicy.start(optimizer) -> None
    Prepare/reuse the display before train(); default no-op.

GraphingPolicy.afterStep(optimizer) -> None
    Read state after continuation; leave numerical state/history unchanged.
    Live scores may use a new p; the completed record belongs to the old p.

GraphingPolicy.finish(optimizer) -> None
    Finalize the display; default no-op. Tolerate partial setup.
```

Both policies are optional. AdamPlotter, BeePlotter, and PSOPlotter implement the
plot toggles above. [Continuation policy configuration and logs](continuation_policy/README.md)
document NaivePolicy, GradPolicy, and the model's optional updateP/channel hook.
FF/Schmidt construction and tuning remain deferred. The legacy CITrainer stays separate.
