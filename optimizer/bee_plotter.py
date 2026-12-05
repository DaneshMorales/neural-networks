"""Read-only Bees monitoring: whole-population CI/weights and per-site candles."""
from copy import deepcopy
from math import ceil, isfinite
from numbers import Real
import weakref

import torch

from .graphing_policy import GraphingPolicy
from .bee_lineage import trace_site_lineages
from .continuation_plots import (draw_ci_vs_p, draw_p_vs_epoch, merge_p_records,
                                 select_p, summary_records, validate_p_component,
                                 ci_zero_line, style_ci_zoom, validate_zoom_limits)


class BeePlotter(GraphingPolicy):
    """Monitor recorded Bees updates; plotting never evaluates the objective.

    Independently toggled panels:
        CI: site-colored candidate markers, with site-center and best curves.
            A density view is available through ci_style='density'.
        Weights: parameter means as color, variance as thickness, best as background.
        Candles: persistent lineage panels retaining every site's LOCAL foragers.
        Geometry (D): current site-distance matrix, then neighborhood radii over time.

    Site colors follow site IDs, not CI ranks. New sites get new curves. Candles
    contain one update's samples: box=25-75%, bar=median, diamond=mean, whiskers=
    min/max. The dashed center is the locally retained CI after that search.
    Global scouts/restart groups are included in the whole-population panels,
    but are not mixed into a site's local-forager candles.

    records: independent CPU plotting snapshots of initial/update/refresh events.
    pRecords: merged best-CI/p observations, including saved continuation summaries.
    ciDensity/ciBinEdges/ciEpochs: fractions per CI bin and their coordinates.
    candleData: all per-site/per-update statistics and raw local CI samples.
    siteLineages/siteToLineage: root -> member IDs / member ID -> root.
    lineageEvents: recorded restart and display-slot scout replacement events.
        These derived histories are refreshed on redraw; records retain every epoch.
    siteDistances/distanceSiteIds: latest RMS distance matrix and its ordered IDs.
    radiusData: site ID -> recorded epoch/p/version/radius points, including retired sites.
    visibleSites/sitePageCount: displayed lineage anchors and available pages.
    parameterInfo/visibleParameters/pageCount: named parameter ranges and paging.
    weightLimits/varianceLimit: last-rendered color/thickness scales.
    figure/axes/renderCount: one figure, panel axes, and completed redraw count.
    axes['site_candles'] maps lineage anchor IDs to their individual axes.
    """

    def __init__(self, *, update_every=10, ci_distribution=True, site_trajectories=True,
                 ci_style='points', ci_bins=60, ci_limits=None, weight_bands=True,
                 ci_vs_p=False, p_vs_epoch=False, p_component=None,
                 zoomed_in=False, zoom_ci_limits=(-1e-5, 1e-5),
                 best_weight_background=True, weight_population='candidates',
                 parameter_tensor=None, parameter_range=None,
                 parameters_per_page=24, parameter_page=0,
                 weight_limits=None, variance_limit=None,
                 site_candles=True, candle_every=10, candle_points=True,
                 candle_site_ids=None, candle_sites_per_page=None, candle_page=0,
                 site_distances=False, site_radii=False,
                 display=True):
        """Validate display settings; import Matplotlib when the monitor attaches.

        update_every: redraw after this many epochs; first/final states also draw.
        ci_distribution: show every candidate evaluated in each update.
        ci_style: 'points' (default) colors each marker by its recorded site ID;
            'density' shows the previous blue histogram. Foragers use their parent
            ID, restart groups their new site ID, and scouts their assigned ID.
            Marker colors match site-center curves and candle panels.
        site_trajectories: overlay colored retained-site CI curves on the main panel.
        ci_vs_p: show all recorded candidate CI at their actual p, in site colors,
            with best-CI training segments, explicit p changes and a latest star.
        p_vs_epoch: show the recorded p schedule. Both default False, require
            scalar p or p_component, and share update_every. ci_limits applies
            to both CI panels. Plotting performs no additional CI evaluations.
        zoomed_in: add a thin near-zero copy below the main CI-vs-epoch and CI-vs-p
            panels when enabled. Uses the SAME samples, site colors and markers.
            zoom_ci_limits defaults to (-1e-5, 1e-5); it must be a finite ordered
            CI interval containing zero. Defaults to False; no extra CI evaluations.
        ci_bins: integer >=2; ci_limits: fixed (low, high), or None for automatic.
        weight_bands: enable the PSO-style parameter panel.
        best_weight_background: color rows by the historical incumbent at each epoch.
        weight_population: 'candidates' includes foragers/restarts/scouts (default);
            'sites' uses retained centers. Variance uses population denominator N.
        parameter_tensor/range/page/limits: same selection and scales as PSOPlotter.
            parameters_per_page=None displays ALL selected weights and biases.
        site_candles: enable per-site box-and-whisker panels as the third section.
        candle_every: display each site's first/last update and epochs divisible by
            this positive integer. Summaries are NEVER pooled across epochs.
        candle_points: overlay each displayed candle's individual forager scores.
        candle_site_ids: distinct nonnegative anchor IDs in display order, or None
            for one persistent panel per INITIAL site. A known anchor shows its
            entire lineage, including ancestors and replacements. Future IDs remain
            empty until known. candle_sites_per_page=None shows ALL selected
            histories; a positive integer enables paging. Only page 0 is valid
            when paging is disabled.
        site_distances: show the latest retained sites' RMS parameter-distance
            matrix. Uses ALL weights and biases, independent of parameter/candle
            filters. Rows follow initial lineages, not changing CI rank. The color
            scale covers the full recorded run, so it does not reset on redraw.
        site_radii: show each retained site's neighborhood half-width versus epoch,
            keeping retired colored segments and R/S replacement markers. Positive
            radii use a log axis; any zero radius switches to a labeled linear axis.
        display: False renders/exports without notebook/GUI output.

        All toggles require bool. Counts/pages require Python ints excluding bool.
        Numeric limits must be finite and ordered; variance_limit must be >0 or None.
        Invalid types/ranges raise TypeError/ValueError. A panel must be enabled.
        Model-dependent parameter selections are checked before training starts.
        Data collection retains every epoch independently of redraw/candle spacing.
        """
        for name, value, minimum in [('update_every', update_every, 1), ('ci_bins', ci_bins, 2),
                                     ('parameter_page', parameter_page, 0), ('candle_every', candle_every, 1),
                                     ('candle_page', candle_page, 0)]:
            self._integer(name, value, minimum)
        if candle_sites_per_page is not None:
            self._integer('candle_sites_per_page', candle_sites_per_page, 1)
        elif candle_page != 0:
            raise ValueError('candle_page must be 0 when candle_sites_per_page=None.')
        if parameters_per_page is not None:
            self._integer('parameters_per_page', parameters_per_page, 1)
        elif parameter_page != 0:
            raise ValueError('parameter_page must be 0 when parameters_per_page=None.')
        for value in (ci_distribution, site_trajectories, weight_bands, best_weight_background,
                      site_candles, candle_points, site_distances, site_radii, ci_vs_p, p_vs_epoch,
                      zoomed_in, display):
            if not isinstance(value, bool):
                raise TypeError('Panel toggles, candle_points, and display must be bool.')
        if not any((ci_distribution, site_trajectories, weight_bands, site_candles,
                    site_distances, site_radii, ci_vs_p, p_vs_epoch)):
            raise ValueError('Enable at least one Bee plot panel.')
        if not isinstance(ci_style, str):
            raise TypeError('ci_style must be a string.')
        if ci_style not in ('points', 'density'):
            raise ValueError("ci_style must be 'points' or 'density'.")
        if not isinstance(weight_population, str):
            raise TypeError('weight_population must be a string.')
        if weight_population not in ('candidates', 'sites'):
            raise ValueError("weight_population must be 'candidates' or 'sites'.")
        self._validate_selection(parameter_tensor, parameter_range)
        validate_p_component(p_component)
        self.zoomed_in = zoomed_in
        self.zoom_ci_limits = validate_zoom_limits(zoom_ci_limits)
        self.ci_vs_p, self.p_vs_epoch, self.p_component = ci_vs_p, p_vs_epoch, p_component
        self.pRecords, self._summary_records, self._summary_index = [], [], 0
        self._validate_site_ids(candle_site_ids)
        if variance_limit is not None:
            if isinstance(variance_limit, bool) or not isinstance(variance_limit, Real):
                raise TypeError('variance_limit must be a positive real number or None.')
            if not isfinite(variance_limit) or variance_limit <= 0:
                raise ValueError('variance_limit must be positive and finite.')
            variance_limit = float(variance_limit)
        self.update_every, self.ci_bins = update_every, ci_bins
        self.ci_style = ci_style
        self.ci_distribution, self.site_trajectories = ci_distribution, site_trajectories
        self.ci_limits = self._limits('ci_limits', ci_limits)
        self.weight_bands, self.best_weight_background = weight_bands, best_weight_background
        self.weight_population, self.display = weight_population, display
        self.weight_limits, self.variance_limit = self._limits('weight_limits', weight_limits), variance_limit
        self.parameter_tensor = parameter_tensor
        self.parameter_range = None if parameter_range is None else tuple(parameter_range)
        self.parameters_per_page, self.parameter_page = parameters_per_page, parameter_page
        self.site_candles, self.candle_every, self.candle_points = site_candles, candle_every, candle_points
        self.candle_site_ids = None if candle_site_ids is None else tuple(candle_site_ids)
        self.candle_sites_per_page, self.candle_page = candle_sites_per_page, candle_page
        self.site_distances, self.site_radii = site_distances, site_radii
        self.siteDistances, self.distanceSiteIds, self.radiusData = torch.empty((0, 0)), [], {}
        self.records, self.parameterInfo, self.visibleParameters = [], [], []
        self.visibleSites, self._site_selection, self._current_site_ids = [], [], []
        self.candleData, self.candleArtists, self.siteColors = {}, {}, {}
        self._initial_site_ids = []
        self._lineages = None
        self.siteLineages, self.siteToLineage, self.lineageEvents = {}, {}, []
        self._selected = []
        self.figure, self.axes, self.renderCount = None, {}, 0
        self.ciDensity, self.ciBinEdges, self.ciEpochs = torch.empty((0, ci_bins)), None, []
        self.weightLimits, self.varianceLimit = None, None
        self._optimizer, self._handle = None, None
        self._history_index, self._refresh_index, self._initial_seen = 0, 0, False
        self._dirty, self._last_render_epoch, self._epoch = False, None, 0
        self._colorbar_axes, self._colorbars = {}, {}
        self._band_key, self._grid, self._layout_key = None, None, None
        self._candle_axes = []
        self._inline = self._gui = False

    def start(self, optimizer):
        """Validate/bind before training and collect any already recorded history."""
        self._bind(optimizer)
        self._collect(optimizer)
        if self.records:
            self._draw()

    def afterStep(self, optimizer):
        """Collect all new update/refresh records; redraw only at the chosen interval."""
        self._bind(optimizer)
        self._collect(optimizer)
        if self._last_render_epoch in (None, 0) or optimizer.epoch % self.update_every == 0:
            self._draw()

    def finish(self, optimizer):
        """Flush the last successful state, including off-interval/failed training exits."""
        if self._optimizer is None or self._optimizer() is not optimizer:
            return
        self._collect(optimizer)
        self._draw()

    @property
    def pageCount(self):
        """Pages in the filtered selection; zero before binding, one for None page size."""
        if not self._selected:
            return 0
        if self.parameters_per_page is None:
            return 1
        return (len(self._selected) + self.parameters_per_page - 1) // self.parameters_per_page

    def setParameterPage(self, page):
        """Select a zero-based page and redraw the same figure immediately.

        No optimizer step/evaluation occurs. Invalid pages leave the old view
        unchanged. Before binding, store the page and validate its upper bound
        against the model when start()/afterStep() binds the plotter. With
        parameters_per_page=None, only page 0 exists.
        """
        self.selectParameters(tensor=self.parameter_tensor, parameter_range=self.parameter_range, page=page)

    def selectParameters(self, *, tensor=None, parameter_range=None, page=0):
        """Replace the tensor/global-range filter and page, then redraw in place.

        tensor=None includes all tensors; range=None includes all their coordinates.
        Empty selections, unknown names, out-of-model ranges, and invalid pages
        raise ValueError without changing the previous view. Global indices refer
        to parameterInfo/getParams() order. This never changes the optimizer.
        """
        self._validate_selection(tensor, parameter_range)
        self._integer('page', page, 0)
        if self.parameters_per_page is None and page != 0:
            raise ValueError('Only page 0 is valid when parameters_per_page=None.')
        selected, visible = [], []
        if self.parameterInfo:
            selected, visible = self._selection(self.parameterInfo, tensor, parameter_range, page)
        self.parameter_tensor = tensor
        self.parameter_range = None if parameter_range is None else tuple(parameter_range)
        self.parameter_page = page
        self._selected, self.visibleParameters = selected, visible
        self._dirty = True
        if self.figure is not None:
            self._draw()

    @property
    def sitePageCount(self):
        """Site pages in the current filter; zero before attachment if no IDs are known."""
        if self.candle_sites_per_page is None:
            return 1 if self._site_selection else 0
        return ceil(len(self._site_selection)/self.candle_sites_per_page)

    def selectSites(self, site_ids=None, *, page=0):
        """Choose persistent lineage panels; redraw without training/scoring.

        None shows lineages rooted in the initial sites, in stable ID order.
        Any known member ID anchors its entire lineage, including retired sites.
        Explicit future IDs are allowed and remain empty until known. A bad
        page/type leaves the previous selection unchanged. Before attachment,
        page bounds for None are deferred until model metadata is available.
        """
        self._validate_site_ids(site_ids)
        self._integer('candle_page', page, 0)
        if self.candle_sites_per_page is None and page != 0:
            raise ValueError('candle_page must be 0 when candle_sites_per_page=None.')
        ids = None if site_ids is None else tuple(site_ids)
        selected, visible = [], []
        if ids is not None or self._optimizer is not None:
            selected, visible = self._site_selection_for(self._initial_site_ids, ids, page)
        self.candle_site_ids, self.candle_page = ids, page
        self._site_selection, self.visibleSites = selected, visible
        self._dirty = True
        if self.figure is not None:
            self._draw()

    def _bind(self, optimizer):
        """Validate Bee metadata before updates; a new optimizer starts a fresh display."""
        if self._optimizer is not None and self._optimizer() is optimizer:
            return
        if optimizer.optimConfig.get('optimizerType') != 'Bee' or not hasattr(optimizer, 'refreshHistory'):
            raise TypeError('BeePlotter requires BeeOptimizer.')
        if self.ci_vs_p or self.p_vs_epoch:
            select_p(getattr(optimizer.model, 'problemConfig', {}).get('p'), self.p_component)
        info = deepcopy(optimizer.parameterInfo)
        selected, visible = self._selection(info, self.parameter_tensor,
                                            self.parameter_range, self.parameter_page)
        current = optimizer.siteIds.tolist()
        initial_ids = (optimizer.initialState['site_ids'].tolist()
                       if optimizer.initialState is not None else current)
        site_selection, visible_sites = self._site_selection_for(
            initial_ids, self.candle_site_ids, self.candle_page)
        self.parameterInfo, self._selected, self.visibleParameters = info, selected, visible
        self._current_site_ids, self._site_selection, self.visibleSites = current, site_selection, visible_sites
        self.records, self.candleData, self.candleArtists, self.siteColors = [], {}, {}, {}
        self.pRecords, self._summary_records, self._summary_index = [], [], 0
        self._initial_site_ids = sorted(initial_ids)
        self._update_lineages()
        self._history_index, self._refresh_index, self._initial_seen = 0, 0, False
        self._dirty, self._last_render_epoch, self._epoch = True, None, optimizer.epoch
        self.renderCount, self._handle = 0, None
        self.ciDensity, self.ciBinEdges, self.ciEpochs = torch.empty((0, self.ci_bins)), None, []
        self.weightLimits, self.varianceLimit = None, None
        self.siteDistances, self.distanceSiteIds, self.radiusData = torch.empty((0, 0)), [], {}
        self._create_figure()
        self._optimizer = weakref.ref(optimizer)

    def _collect(self, optimizer):
        """Copy scores and small statistics, never retaining full candidate-weight histories.

        Update density/weight means use all evaluated candidates, excluding the
        incumbent-only rescore. At refresh, only retained sites have fresh CI;
        use those sites for that epoch's latest-context raster/weight statistics.
        Cached initialState after a pre-training refresh also uses the sites.
        Keep every old-context event in records; curves break on version changes.
        """
        incoming = []
        if optimizer.initialState is not None and not self._initial_seen:
            incoming.append(optimizer.initialState)
            self._initial_seen = True
        incoming.extend(optimizer.history[self._history_index:])
        incoming.extend(optimizer.refreshHistory[self._refresh_index:])
        for row in incoming:
            point = {key: row[key] for key in ('epoch', 'event', 'objective_version', 'p', 'best_objective')}
            evaluations = row['evaluations']
            member_mask = torch.tensor(
                [kind != 'incumbent' for kind in evaluations['kinds']], dtype=torch.bool)
            values = evaluations['objectives'][member_mask]
            candidate_ids = evaluations['site_ids'][member_mask]
            if values.numel() == 0:
                values = row['site_objectives']
                candidate_ids = row['site_ids']
            point['candidate_objectives'] = values.detach().cpu().clone()
            point['candidate_site_ids'] = candidate_ids.detach().cpu().clone()
            for key in ('site_ids', 'site_objectives', 'restarted_site_ids'):
                point[key] = row[key].detach().cpu().clone()
            if self.site_distances:
                # Store only S x S distances, not another S x D weight history.
                positions = row['positions'].detach().cpu().double()
                point['site_distances'] = torch.cdist(
                    positions, positions, compute_mode='donot_use_mm_for_euclid_dist') / positions.shape[1]**.5
            if self.site_radii:
                point['neighborhood_radii'] = row['neighborhood_radii'].detach().cpu().clone()
            restart_mask = torch.tensor(
                [kind == 'restart' for kind in evaluations['kinds']], dtype=torch.bool)
            point['restart_links'] = []
            for new_site in evaluations['site_ids'][restart_mask].unique().tolist():
                group = restart_mask & (evaluations['site_ids'] == new_site)
                parent = int(evaluations['parent_site_ids'][group][0])
                point['restart_links'].append(dict(old_site_id=parent, new_site_id=new_site,
                                                   new_ci=float(evaluations['objectives'][group].max())))
            if self.weight_bands:
                if self.weight_population == 'candidates' and member_mask.any():
                    positions = evaluations['positions'][member_mask].detach().cpu().double()
                    mean, variance = positions.mean(dim=0), positions.var(dim=0, unbiased=False)
                else:
                    mean, variance = row['parameter_mean'], row['parameter_variance']
                point['parameter_mean'] = mean.detach().cpu().clone()
                point['parameter_variance'] = variance.detach().cpu().clone()
                if self.best_weight_background:
                    point['best_position'] = row['best_position'].detach().cpu().clone()
            if self.site_candles:
                local_mask = torch.tensor(
                    [kind == 'forager' for kind in evaluations['kinds']], dtype=torch.bool)
                parents = evaluations['parent_site_ids']
                point['foragers'] = {int(site): evaluations['objectives'][local_mask & (parents == site)].detach().cpu().clone()
                                     for site in parents[local_mask].unique()}
            self.records.append(point)
        if incoming:
            order = {'initial': 0, 'update': 1, 'refresh': 2}
            self.records.sort(key=lambda row: (row['epoch'], row['objective_version'], order[row['event']]))
            self._dirty = True
        self._history_index, self._refresh_index = len(optimizer.history), len(optimizer.refreshHistory)
        self._epoch = optimizer.epoch
        self._current_site_ids = optimizer.siteIds.tolist()
        self._site_selection, self.visibleSites = self._site_selection_for(
            self._initial_site_ids, self.candle_site_ids, self.candle_page)
        if self.ci_vs_p or self.p_vs_epoch:
            history = getattr(optimizer, 'continuationHistory', ())
            summaries = summary_records(history[self._summary_index:])
            self._summary_records.extend(summaries)
            self._summary_index = len(history)
            self._dirty = self._dirty or bool(summaries)

    def _update_lineages(self):
        """Reconstruct all replacement relationships, including retired histories."""
        self._lineages = trace_site_lineages(self.records, self._initial_site_ids)
        self.siteLineages = self._lineages.members
        self.siteToLineage = self._lineages.root_for_site
        self.lineageEvents = self._lineages.events

    def _selection(self, info, tensor, parameter_range, page):
        """Return all filtered global indices and the selected page; reject empty views."""
        if tensor is not None and tensor not in [item['name'] for item in info]:
            raise ValueError(f'Unknown parameter tensor {tensor!r}. See parameterInfo for names.')
        count = info[-1]['stop']
        start, stop = (0, count) if parameter_range is None else parameter_range
        if stop > count:
            raise ValueError(f'parameter_range must lie within [0, {count}).')
        selected = [i for item in info if tensor is None or item['name'] == tensor
                    for i in range(max(start, item['start']), min(stop, item['stop']))]
        if not selected:
            raise ValueError('Parameter selection is empty.')
        if self.parameters_per_page is None:
            return selected, selected[:]
        if page * self.parameters_per_page >= len(selected):
            raise ValueError('Parameter page is outside the filtered selection.')
        offset = page * self.parameters_per_page
        return selected, selected[offset:offset + self.parameters_per_page]

    def _latest_rows(self):
        """Choose the last context at each epoch for density/bands; retain all events in records."""
        latest = {row['epoch']: row for row in self.records}
        return [latest[epoch] for epoch in sorted(latest)]

    def _site_selection_for(self, initial_ids, requested_ids, page):
        """Keep default panels rooted in the initial sites throughout the run."""
        selected = sorted(initial_ids) if requested_ids is None else list(requested_ids)
        if self.candle_sites_per_page is None:
            return selected, selected[:]
        if selected and page*self.candle_sites_per_page >= len(selected):
            raise ValueError('Candle page is outside the site selection.')
        start = page*self.candle_sites_per_page
        return selected, selected[start:start+self.candle_sites_per_page]

    def _create_figure(self):
        """Create one reusable figure and detect notebook versus GUI publication."""
        if self.figure is not None:
            return
        import matplotlib
        import matplotlib.pyplot as plt
        try:
            from IPython import get_ipython
            shell = get_ipython()
        except ImportError:
            shell = None
        backend = matplotlib.get_backend().lower()
        self._inline = shell is not None and ('inline' in backend or hasattr(shell, 'kernel'))
        self._gui = not self._inline and 'inline' not in backend and backend not in (
            'agg', 'pdf', 'ps', 'svg', 'pgf', 'cairo', 'template')
        self.figure = plt.figure(figsize=(11.5, 8), constrained_layout=True)
        if self._inline:
            plt.close(self.figure)

    def _ensure_layout(self):
        """Arrange CI, weights, candles, then D's matrix and compact radius timeline."""
        heights = [3.3] if self.ci_distribution or self.site_trajectories else []
        if heights and self.zoomed_in:
            heights.append(1.3)
        if self.ci_vs_p:
            heights.append(3.3)
            if self.zoomed_in:
                heights.append(1.3)
        if self.p_vs_epoch:
            heights.append(2.0)
        if self.weight_bands:
            heights.extend([max(2.4, .19*len(self.visibleParameters)), .55])
        if self.site_candles:
            heights.append(2.8*max(1, ceil(len(self.visibleSites)/3)))
        if self.site_distances:
            heights.append(4.8)
        if self.site_radii:
            heights.append(2.0)
        key = (self.ci_distribution or self.site_trajectories, self.weight_bands,
               self.site_candles, len(self.visibleSites), self.site_distances, self.site_radii,
               self.ci_vs_p, self.p_vs_epoch, self.zoomed_in)
        self.figure.set_size_inches(11.5, sum(heights), forward=True)
        if key != self._layout_key:
            self.figure.clear()
            self.axes, self._colorbar_axes, self._colorbars = {}, {}, {}
            self._grid = self.figure.add_gridspec(len(heights), 2, width_ratios=[
                                                  1, .035], height_ratios=heights)
            row = 0
            if key[0]:
                self.axes['ci'] = self.figure.add_subplot(self._grid[row, 0])
                self._colorbar_axes['ci'] = self.figure.add_subplot(self._grid[row, 1])
                row += 1
                if self.zoomed_in:
                    self.axes['ci_zoom'] = self.figure.add_subplot(self._grid[row, 0], sharex=self.axes['ci'])
                    row += 1
            for name, enabled in [('ci_vs_p', self.ci_vs_p), ('p_vs_epoch', self.p_vs_epoch)]:
                if enabled:
                    self.axes[name] = self.figure.add_subplot(self._grid[row, 0])
                    row += 1
                    if name == 'ci_vs_p' and self.zoomed_in:
                        self.axes[name+'_zoom'] = self.figure.add_subplot(self._grid[row, 0], sharex=self.axes[name])
                        row += 1
            if self.weight_bands:
                self.axes['weight_bands'] = self.figure.add_subplot(self._grid[row, 0])
                self._colorbar_axes['weight_bands'] = self.figure.add_subplot(self._grid[row, 1])
                self._band_key = self.figure.add_subplot(self._grid[row+1, 0])
                row += 2
            self._candle_axes = []
            if self.site_candles:
                count = max(1, len(self.visibleSites))
                columns = min(3, count)
                subgrid = self._grid[row, 0].subgridspec(ceil(count/columns), columns)
                self._candle_axes = [self.figure.add_subplot(
                    subgrid[i//columns, i % columns]) for i in range(count)]
                row += 1
            if self.site_distances:
                # Center the square matrix, keeping its colorbar beside it.
                subgrid = self._grid[row, :].subgridspec(1, 4, width_ratios=[.5, 1, .04, .5])
                self.axes['site_distances'] = self.figure.add_subplot(subgrid[0, 1])
                self._colorbar_axes['site_distances'] = self.figure.add_subplot(subgrid[0, 2])
                row += 1
            if self.site_radii:
                self.axes['site_radii'] = self.figure.add_subplot(self._grid[row, 0])
            self._layout_key = key
        else:
            self._grid.set_height_ratios(heights)
        if self.site_candles:
            self.axes['site_candles'] = dict(zip(self.visibleSites, self._candle_axes))

    def _draw(self):
        """Render cached data through the same display ID; no model/objective access."""
        if not self._dirty:
            return
        from matplotlib.ticker import MaxNLocator
        self._update_lineages()
        self._ensure_layout()
        latest = self._latest_rows()
        if self.ci_vs_p or self.p_vs_epoch:
            self.pRecords = merge_p_records(self.records, self._summary_records)
        for name in ('ci', 'ci_vs_p', 'p_vs_epoch', 'weight_bands'):
            if name not in self.axes:
                continue
            axis = self.axes[name]
            axis.clear()
            if name == 'ci':
                self._draw_ci(axis, latest)
            elif name == 'ci_vs_p':
                draw_ci_vs_p(axis, self.pRecords, component=self.p_component, population=self.records,
                             sample_key='candidate_objectives', sample_ids_key='candidate_site_ids',
                             site_color=self._site_color, ci_limits=self.ci_limits)
            elif name == 'p_vs_epoch':
                draw_p_vs_epoch(axis, self.pRecords, component=self.p_component)
            else:
                self._draw_weights(axis, latest)
                axis.set_title(f"{self.weight_population.capitalize()}: mean / variance; best weights in background"
                               if self.best_weight_background else f'{self.weight_population.capitalize()}: mean / variance')
                axis.set_title(axis.get_title()+f' · page {self.parameter_page+1}/{self.pageCount}')
            if name != 'ci_vs_p':
                axis.set_xlim(-.5, max(.5, self._epoch+.5))
                axis.set_xlabel('Epoch')
                axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        for name in ('ci', 'ci_vs_p'):
            if name+'_zoom' not in self.axes:
                continue
            axis = self.axes[name+'_zoom']
            axis.clear()
            if name == 'ci':
                self._draw_ci(axis, latest, colorbar=False)
            else:
                draw_ci_vs_p(axis, self.pRecords, component=self.p_component, population=self.records,
                             sample_key='candidate_objectives', sample_ids_key='candidate_site_ids',
                             site_color=self._site_color, ci_limits=self.ci_limits)
            axis.set_xlim(self.axes[name].get_xlim())
            style_ci_zoom(axis, self.zoom_ci_limits)
        if self.site_candles:
            self._draw_candles()
        if self.site_distances:
            self._draw_site_distances(latest)
        if self.site_radii:
            self._draw_site_radii()
        self.figure.canvas.draw()
        self._publish()
        self.renderCount += 1
        self._last_render_epoch, self._dirty = self._epoch, False

    def _draw_site_distances(self, latest):
        """Show the latest retained centers; persistent lineage order avoids rank shuffling."""
        axis = self.axes['site_distances']
        axis.clear()
        if not latest:
            self._colorbar_axes['site_distances'].set_visible(False)
            axis.text(.5, .5, 'No scored sites yet', ha='center', transform=axis.transAxes)
            return
        row = latest[-1]
        ids = row['site_ids'].tolist()
        order = sorted(range(len(ids)), key=lambda i: (self.siteToLineage[ids[i]], ids[i]))
        self.distanceSiteIds = [ids[i] for i in order]
        self.siteDistances = row['site_distances'][order][:, order].clone()
        limit = max(float(record['site_distances'].max()) for record in self.records) or 1.0
        image = axis.imshow(self.siteDistances.numpy(), cmap='Blues', vmin=0, vmax=limit, aspect='equal')
        labels = [f'Site {site}' for site in self.distanceSiteIds]
        axis.set_xticks(range(len(ids)), labels, rotation=45, ha='right')
        axis.set_yticks(range(len(ids)), labels)
        for ticks in (axis.get_xticklabels(), axis.get_yticklabels()):
            for tick, site in zip(ticks, self.distanceSiteIds):
                tick.set_color(self._site_color(site))
        if len(ids) <= 12:
            for i in range(len(ids)):
                for j in range(len(ids)):
                    value = float(self.siteDistances[i, j])
                    axis.text(j, i, '—' if i == j else f'{value:.2g}', ha='center', va='center',
                              color='white' if value > limit*.55 else '#273442', fontsize=8)
        axis.set_title(f"Site-center distances · epoch {row['epoch']}")
        axis.tick_params(length=0)
        self._colorbar_axes['site_distances'].set_visible(True)
        self._colorbar('site_distances', image, 'RMS weight difference (all parameters)')

    def _draw_site_radii(self):
        """Keep every site's retained radius history; never connect replacement identities."""
        from matplotlib.ticker import MaxNLocator
        axis = self.axes['site_radii']
        axis.clear()
        self.radiusData = {}
        for row in self.records:
            for site, radius in zip(row['site_ids'].tolist(), row['neighborhood_radii'].tolist()):
                self.radiusData.setdefault(site, []).append(dict(
                    epoch=row['epoch'], p=row['p'], objective_version=row['objective_version'], radius=radius))
        active = set(self._current_site_ids)
        positive = all(point['radius'] > 0 for points in self.radiusData.values() for point in points)
        for site, points in sorted(self.radiusData.items()):
            axis.step([point['epoch'] for point in points], [point['radius'] for point in points],
                      where='post', marker='.', markersize=2, linewidth=1.1,
                      color=self._site_color(site), label=f'Site {site}' if site in active else '_nolegend_')
        scale = 'log' if self.radiusData and positive else 'linear'
        axis.set_yscale(scale)
        if scale == 'linear':
            axis.set_ylim(bottom=0)
        axis.set(title='Neighborhood sizes', xlabel='Epoch',
                 ylabel=f'Radius per parameter ({scale} scale)', xlim=(-.5, max(.5, self._epoch+.5)))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        self._draw_lineage_events(axis, self.lineageEvents)
        axis.grid(axis='y', alpha=.15)
        if self.radiusData:
            axis.legend(loc='best', fontsize=7, ncol=min(6, len(active)+2))

    def _score_limits(self, values):
        """Use explicit CI limits or pad all supplied finite observed scores."""
        if self.ci_limits is not None:
            return self.ci_limits
        low, high = float(values.min()), float(values.max())
        padding = max((high-low)*.025, max(abs(low), abs(high))*.01, 1e-12)
        return low-padding, high+padding

    def _site_color(self, site_id):
        """Use stable site colors; gray marks unretained initial scouts (ID -1)."""
        if site_id not in self.siteColors:
            if site_id < 0:
                self.siteColors[site_id] = (.5, .5, .5)
                return self.siteColors[site_id]
            from colorsys import hsv_to_rgb
            # A golden-angle hue avoids exact palette repeats after ten births.
            hue = (.58 + site_id * .618033988749895) % 1
            self.siteColors[site_id] = hsv_to_rgb(hue, .65, .78)
        return self.siteColors[site_id]

    def _draw_ci(self, axis, latest, *, colorbar=True):
        """Show candidates/centers; the zoom uses colorbar=False to retain the main scale."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
        axis.set(title='Whole-swarm CI distribution, sites, and best CI', ylabel='CI (bits)')
        if colorbar:
            self._colorbar_axes['ci'].set_visible(
                self.ci_distribution and self.ci_style == 'density' and bool(latest))
        if not latest:
            axis.text(.5, .5, 'No CI samples yet', ha='center', transform=axis.transAxes)
            ci_zero_line(axis, include_zero=self.ci_limits is None)
            return
        values = torch.cat([row['candidate_objectives'] for row in self.records] +
                           [row['site_objectives'] for row in self.records] +
                           [torch.tensor([row['best_objective']], dtype=torch.float64) for row in self.records])
        low, high = self._score_limits(values)
        if self.ci_distribution:
            self.ciBinEdges = torch.linspace(low, high, self.ci_bins+1, dtype=torch.float64)
            self.ciEpochs = list(range(latest[0]['epoch'], latest[-1]['epoch']+1))
            self.ciDensity = torch.full((len(self.ciEpochs), self.ci_bins), float('nan'), dtype=torch.float64)
            for row in latest:
                scores = row['candidate_objectives']
                self.ciDensity[row['epoch']-self.ciEpochs[0]
                               ] = torch.histogram(scores, bins=self.ciBinEdges).hist/scores.numel()
            if self.ci_style == 'density':
                counts = [row['candidate_objectives'].numel() for row in self.records]
                palette = plt.get_cmap('Blues')(torch.linspace(.22, 1, 256).numpy())
                cmap = LinearSegmentedColormap.from_list('bee_density', palette).with_extremes(bad='white')
                norm = LogNorm(1/max(counts), 1) if max(counts) > 1 else Normalize(0, 1)
                edges = torch.arange(self.ciEpochs[0]-.5, self.ciEpochs[-1]+1.5, dtype=torch.float64)
                colors = self.ciDensity.T.masked_fill(self.ciDensity.T == 0, float('nan'))
                image = axis.pcolormesh(edges.numpy(), self.ciBinEdges.numpy(), colors.numpy(),
                                        shading='flat', cmap=cmap, norm=norm, rasterized=True)
                if colorbar:
                    self._colorbar('ci', image, 'Candidate fraction per CI bin')
            else:
                self._draw_candidate_points(axis, latest)
        if self.site_trajectories:
            paths = {}
            for row in self.records:
                for site_id, score in zip(row['site_ids'].tolist(), row['site_objectives'].tolist()):
                    path = paths.setdefault(site_id, dict(epochs=[], scores=[], version=None))
                    if path['version'] is not None and path['version'] != row['objective_version']:
                        path['epochs'].append(float('nan'))
                        path['scores'].append(float('nan'))
                    path['epochs'].append(row['epoch'])
                    path['scores'].append(score)
                    path['version'] = row['objective_version']
            active = set(self._current_site_ids)
            for site_id, path in sorted(paths.items()):
                axis.plot(path['epochs'], path['scores'], color=self._site_color(site_id), linewidth=.9, marker='.', markersize=2,
                          label=f'Site {site_id}' if site_id in active else '_nolegend_')
        epochs, best = [], []
        version = None
        for row in self.records:
            if version is not None and version != row['objective_version']:
                epochs.append(float('nan'))
                best.append(float('nan'))
                axis.axvline(row['epoch'], color='.45', linestyle=':', linewidth=.8)
                axis.text(row['epoch'], .98, f"p={row['p']}", rotation=90, va='top',
                          transform=axis.get_xaxis_transform(), fontsize=7, color='.4')
            epochs.append(row['epoch'])
            best.append(row['best_objective'])
            version = row['objective_version']
        axis.plot(epochs, best, color='#222222', linestyle='--', linewidth=1.6, label='Best CI', zorder=5)
        self._draw_lineage_events(axis, self.lineageEvents)
        axis.set_ylim(low, high)
        ci_zero_line(axis, include_zero=self.ci_limits is None)
        axis.legend(loc='best', fontsize=8, ncol=min(3, len(self._current_site_ids)+1))
        axis.grid(alpha=.12)

    def _draw_lineage_events(self, axis, events, *, legend=True):
        """Mark actual restart epochs (R) and scout-filled display slots (S).

        Markers sit in a strip at the TOP of the axes; their height is not a CI
        measurement. Colors identify the new site. Full IDs and CI values remain
        in lineageEvents, including a restart discarded in the same update.
        """
        restart_epochs = {event['epoch'] for event in events if event['kind'] == 'restart'}
        scout_epochs = {event['epoch'] for event in events if event['kind'] == 'scout_replacement'}
        for epoch in sorted(restart_epochs | scout_epochs):
            axis.axvline(epoch, color='.45', linestyle=':', linewidth=.65, alpha=.4)
        for kind, symbol, height, label in [('restart', '$R$', .97, 'Restart'),
                                            ('scout_replacement', '$S$', .90, 'Scout replacement')]:
            selected = [event for event in events if event['kind'] == kind]
            if selected:
                axis.scatter([event['epoch'] for event in selected], [height] * len(selected),
                             c=[self._site_color(event['new_site_id']) for event in selected],
                             marker=symbol, s=35, transform=axis.get_xaxis_transform(), zorder=6,
                             label=label if legend else f'_lineage_{kind}')

    def _draw_candidate_points(self, axis, latest):
        """Draw every current-context candidate using its own recorded identity color.

        One scatter collection retains an individual color for every observation.
        Candidate IDs are paired with their scores before any rank-based selection;
        discarded foragers and scouts therefore keep their correct colors too.
        """
        epochs = torch.cat([torch.full_like(row['candidate_objectives'], row['epoch']) for row in latest])
        scores = torch.cat([row['candidate_objectives'] for row in latest])
        ids = torch.cat([row['candidate_site_ids'] for row in latest])
        colors = [self._site_color(site_id) for site_id in ids.tolist()]
        axis.scatter(epochs, scores, c=colors, s=7, alpha=.55, linewidths=0,
                     label='_candidate_points', rasterized=True, zorder=2)
        if not self.site_trajectories:
            for site_id in sorted(self._current_site_ids):
                axis.scatter([], [], color=self._site_color(site_id), s=12, label=f'Site {site_id}')

    def _draw_weights(self, axis, latest):
        """Color each scalar's mean; thickness is variance, with optional best-weight background.

        Automatic weight limits include both mean and incumbent values when the
        background is enabled, across all selected parameters/pages and epochs.
        Explicit limits apply to both. Outlined bands remain visible when colors
        agree; zero variance retains the same thin baseline in either mode.
        """
        from matplotlib.collections import PolyCollection
        from matplotlib.colors import Normalize
        from matplotlib.lines import Line2D
        title = ('Best weights in background; mean / variance bands'
                 if self.best_weight_background else 'Mean weights; band thickness = variance')
        axis.set(ylabel='Flattened parameters',
                 title=f'{title} · page {self.parameter_page + 1}/{self.pageCount}')
        self._band_key.clear()
        self._band_key.set_axis_off()
        self._colorbar_axes['weight_bands'].set_visible(bool(latest))
        if not latest:
            axis.text(0.5, 0.5, 'No weight samples yet', ha='center', transform=axis.transAxes)
            return
        means = torch.stack([row['parameter_mean'] for row in latest])
        variances = torch.stack([row['parameter_variance'] for row in latest])
        limit = float(means[:, self._selected].abs().max())
        best_weights = None
        if self.best_weight_background:
            best_weights = torch.stack([row['best_position'] for row in latest])
            limit = max(limit, float(best_weights[:, self._selected].abs().max()))
        limit = limit or 1.0
        self.weightLimits = self.weight_limits or (-limit, limit)
        observed_variance = float(variances[:, self._selected].max())
        self.varianceLimit = self.variance_limit if self.variance_limit is not None else observed_variance
        norm = Normalize(*self.weightLimits)
        epochs = torch.tensor([row['epoch'] for row in latest], dtype=torch.float64)
        labels = []
        axis.set_facecolor('#f3f4f6')
        if best_weights is not None:
            self._draw_best_weight_background(axis, epochs, best_weights, norm)
        for lane, index in enumerate(self.visibleParameters):
            ratio = (variances[:, index] / self.varianceLimit).clamp(0,
                                                                     1) if self.varianceLimit else variances[:, index] * 0
            half = (0.08 + 0.80 * ratio) / 2
            left, right = epochs - 0.5, epochs + 0.5
            bottom, top = lane - half, lane + half
            vertices = torch.stack([torch.stack([left, bottom], dim=1),
                                    torch.stack([right, bottom], dim=1),
                                    torch.stack([right, top], dim=1),
                                    torch.stack([left, top], dim=1)], dim=1)
            image = PolyCollection(vertices.numpy(), array=means[:, index].numpy(),
                                   cmap='RdBu_r', norm=norm, edgecolors='none', rasterized=True, zorder=1)
            axis.add_collection(image)
            for edge in [bottom, top]:
                if self.best_weight_background:
                    axis.step(epochs.numpy(), edge.numpy(), where='mid',
                              color='white', linewidth=1.05, zorder=2)
                    axis.step(epochs.numpy(), edge.numpy(), where='mid',
                              color='#414957', linewidth=0.28, zorder=3)
                else:
                    axis.step(epochs.numpy(), edge.numpy(), where='mid', color='0.65', linewidth=0.25)
            info = next(item for item in self.parameterInfo if item['start'] <= index < item['stop'])
            labels.append(f"{index} · {info['name']} [{index - info['start']}]")
        axis.set_ylim(-0.6, len(self.visibleParameters) - 0.4)
        axis.set_yticks(range(len(labels)), labels, fontsize=7.5)
        color_label = 'Weight (mean / best)' if self.best_weight_background else 'Mean weight'
        self._colorbar('weight_bands', image, color_label)
        ratios = [0, 0.5, 1] if self.varianceLimit else [0]
        handles = [Line2D([0], [0], color='0.5', linewidth=1 + 8 * ratio,
                          label=f'{ratio * self.varianceLimit:.3g}') for ratio in ratios]
        title = 'Band thickness: variance (linear; thin line = zero)'
        if self.variance_limit is not None:
            title += f'; capped at {self.varianceLimit:.3g}'
        self._band_key.legend(handles=handles, title=title, loc='center', ncol=len(handles),
                              frameon=False, fontsize=8, title_fontsize=8)

    def _draw_best_weight_background(self, axis, epochs, best_weights, norm):
        """Paint best-so-far values at their recorded epochs for every visible row.

        Use the latest context at refresh epochs, matching the bands. Empty
        epochs stay blank. No interpolation or reuse of the final best model's
        weights for earlier epochs; all values come from historical records.
        """
        first, last = int(epochs[0]), int(epochs[-1])
        values = torch.full((len(self.visibleParameters), last - first + 1),
                            float('nan'), dtype=best_weights.dtype)
        values[:, (epochs - first).long()] = best_weights[:, self.visibleParameters].T
        axis.imshow(values.numpy(), origin='lower', interpolation='nearest', aspect='auto',
                    extent=(first - 0.5, last + 0.5, -0.5, len(self.visibleParameters) - 0.5),
                    cmap='RdBu_r', norm=norm, zorder=0)
        for boundary in range(len(self.visibleParameters) - 1):
            axis.axhline(boundary + 0.5, color='white', linewidth=0.7, zorder=4)

    def _colorbar(self, name, image, label):
        """Reuse the panel's colorbar instead of accumulating axes at every redraw."""
        if name not in self._colorbars:
            self._colorbars[name] = self.figure.colorbar(image, cax=self._colorbar_axes[name])
        else:
            self._colorbars[name].update_normal(image)
        self._colorbars[name].set_label(label)

    def _candle_data(self):
        """Build per-update local summaries; comparisons never cross objective versions.

        Recover the locally retained center as max(previous center, best forager).
        This includes the final local search of a site displaced by a later scout.
        Initial/scout/restart/rescore batches never become local-forager candles.
        """
        data, previous = {}, {}
        version = None
        for row in self.records:
            if version != row['objective_version']:
                previous = {}
            for site_id, scores in row.get('foragers', {}).items():
                quantiles = torch.quantile(scores.double(), torch.tensor([.25, .5, .75], dtype=torch.float64))
                high = float(scores.max())
                point = dict(site_id=site_id, epoch=row['epoch'], objective_version=row['objective_version'], p=row['p'],
                             scores=scores.clone(), sample_count=scores.numel(),
                             min=float(scores.min()), q1=float(quantiles[0]), median=float(quantiles[1]),
                             q3=float(quantiles[2]), max=high, mean=float(scores.mean()),
                             center=max(previous.get(site_id, high), high))
                data.setdefault(site_id, []).append(point)
            previous = dict(zip(row['site_ids'].tolist(), row['site_objectives'].tolist()))
            version = row['objective_version']
        return data

    def _center_histories(self):
        """Collect initial/retained/local/restart centers, including lost local winners."""
        histories = {}
        for row in self.records:
            for site_id, value in zip(row['site_ids'].tolist(), row['site_objectives'].tolist()):
                histories.setdefault(site_id, {})[(row['epoch'], row['objective_version'])] = value
        for site_id, points in self.candleData.items():
            for point in points:
                histories.setdefault(site_id, {})[
                    (point['epoch'], point['objective_version'])] = point['center']
        for event in self.lineageEvents:
            histories.setdefault(event['new_site_id'], {})[
                (event['epoch'], event['objective_version'])] = event['new_ci']
        return histories

    def _draw_center_history(self, axis, members, histories):
        """Keep each site's colored segment; do not smooth across replacements or p changes."""
        for site_id in members:
            epochs, values = [], []
            previous_version = None
            for (epoch, version), value in sorted(histories.get(site_id, {}).items()):
                if previous_version is not None and previous_version != version:
                    epochs.append(float('nan'))
                    values.append(float('nan'))
                epochs.append(epoch)
                values.append(value)
                previous_version = version
            if epochs:
                axis.plot(epochs, values, color=self._site_color(site_id), linestyle='--',
                          linewidth=1.1, marker='.', markersize=2)

    def _draw_candles(self):
        """Draw A's persistent timelines, retaining each member's own local-forager candles.

        Default panels stay rooted in the initial sites. A restart appends a new
        colored segment to the same panel. Scouts fill vacated display histories
        with an explicit S event; these slot links do not imply search ancestry.
        Each candle still summarizes ONE site's foragers from ONE update.
        """
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.ticker import MaxNLocator
        self.candleData = self._candle_data()
        self.candleArtists = {}
        histories = self._center_histories()
        families = {}
        observed = []
        for anchor in self.visibleSites:
            root = self.siteToLineage.get(anchor, anchor)
            members = self.siteLineages.get(root, [anchor])
            families[anchor] = (root, members)
            for site_id in members:
                observed.extend(point['scores'] for point in self.candleData.get(site_id, []))
                values = list(histories.get(site_id, {}).values())
                if values:
                    observed.append(torch.tensor(values, dtype=torch.float64))
        limits = self._score_limits(torch.cat(observed)) if observed else self.ci_limits

        for anchor, axis in self.axes['site_candles'].items():
            axis.clear()
            root, members = families[anchor]
            chain = ' → '.join(map(str, members)) if len(
                members) <= 4 else f'{members[0]} → … → {members[-1]}'
            axis.set(title=f'Lineage {root}: sites {chain}', xlabel='Epoch', ylabel='CI (bits)')
            axis.set_xlim(-.5, max(.5, self._epoch+.5))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            if limits is not None:
                axis.set_ylim(*limits)

            # Apply candle spacing inside EACH site's lifetime, preserving both
            # sides of a replacement even when its epoch is off the spacing grid.
            selected = []
            for site_id in members:
                points = self.candleData.get(site_id, [])
                selected.extend(point for i, point in enumerate(points)
                                if i in (0, len(points)-1) or point['epoch'] % self.candle_every == 0)
            selected.sort(key=lambda point: (point['epoch'], point['objective_version']))
            if selected:
                positions = [point['epoch'] for point in selected]
                gaps = [b-a for a, b in zip(positions, positions[1:]) if b > a]
                width = min(.55*self.candle_every, .65*min(gaps)) if gaps else .55*self.candle_every
                width = min(width, 5)
                stats = [dict(q1=point['q1'], med=point['median'], q3=point['q3'],
                              whislo=point['min'], whishi=point['max'], fliers=[]) for point in selected]
                artists = axis.bxp(stats, positions=positions, widths=width, showfliers=False,
                                   patch_artist=True, manage_ticks=False,
                                   medianprops=dict(color='#222222', linewidth=1.2))
                for i, point in enumerate(selected):
                    color = self._site_color(point['site_id'])
                    artists['boxes'][i].set(facecolor=(*color[:3], .25), edgecolor=color)
                    for line in artists['whiskers'][2*i:2*i+2] + artists['caps'][2*i:2*i+2]:
                        line.set_color(color)
                    if self.candle_points:
                        jitter = torch.linspace(-width*.3, width*.3, point['sample_count'])
                        axis.scatter(point['epoch']+jitter, point['scores'], s=6, color=color,
                                     alpha=.22, linewidths=0)
                artists['means'] = axis.scatter(positions, [point['mean'] for point in selected],
                                                marker='D', s=15, color='#222222', edgecolors='white',
                                                linewidths=.35, zorder=4)
                artists['site_ids'] = [point['site_id'] for point in selected]
                artists['epochs'] = positions
                self.candleArtists[anchor] = artists
            else:
                axis.text(.5, .5, 'No local forager samples yet', ha='center', va='center',
                          transform=axis.transAxes, fontsize=9)
            self._draw_center_history(axis, members, histories)
            events = [event for event in self.lineageEvents if event['lineage_id'] == root]
            self._draw_lineage_events(axis, events, legend=False)
            ci_zero_line(axis, include_zero=self.ci_limits is None)
            axis.grid(axis='y', alpha=.15)

        if self.visibleSites:
            first = self.axes['site_candles'][self.visibleSites[0]]
            first.legend(handles=[Patch(facecolor='.5', alpha=.3, label='25–75%'),
                                  Line2D([0], [0], color='#222222', label='Median'),
                                  Line2D([0], [0], color='#222222', marker='D',
                                         linestyle='none', markersize=4, label='Mean'),
                                  Line2D([0], [0], color='.4', linestyle='--', label='Center'),
                                  Line2D([0], [0], color='.3', marker='$R$',
                                         linestyle='none', label='Restart'),
                                  Line2D([0], [0], color='.3', marker='$S$', linestyle='none', label='Scout replacement')],
                         loc='best', fontsize=7, ncol=2, title='Whiskers: min–max', title_fontsize=8)

    def _publish(self):
        """Update one notebook display/window; leave tqdm and other cell output intact."""
        if not self.display:
            return
        if self._inline:
            if self._handle is None:
                from IPython.display import display
                self._handle = display(self.figure, display_id=True)
            else:
                self._handle.update(self.figure)
        elif self._gui:
            self.figure.show()
            self.figure.canvas.flush_events()

    @staticmethod
    def _integer(name, value, minimum):
        """Validate a Python integer setting, excluding bool."""
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f'{name} must be a Python int >= {minimum}.')

    @classmethod
    def _validate_selection(cls, tensor, parameter_range):
        """Validate filter types; model-dependent range/name checks occur on binding."""
        if tensor is not None and not isinstance(tensor, str):
            raise TypeError('parameter_tensor must be a tensor name string or None.')
        if parameter_range is not None:
            if not isinstance(parameter_range, (tuple, list)) or len(parameter_range) != 2:
                raise TypeError('parameter_range must be a (start, stop) pair or None.')
            start, stop = parameter_range
            cls._integer('parameter_range start', start, 0)
            cls._integer('parameter_range stop', stop, 1)
            if start >= stop:
                raise ValueError('parameter_range requires start < stop.')

    @staticmethod
    def _limits(name, value):
        """Normalize finite ordered numeric plot limits, with None meaning automatic."""
        if value is None:
            return None
        if (not isinstance(value, (tuple, list)) or len(value) != 2
                or any(isinstance(item, bool) or not isinstance(item, Real) for item in value)):
            raise TypeError(f'{name} must be a real (low, high) pair or None.')
        low, high = map(float, value)
        if not isfinite(low) or not isfinite(high) or low >= high:
            raise ValueError(f'{name} must be finite with low < high.')
        return low, high

    @classmethod
    def _validate_site_ids(cls, value):
        """Accept None or a nonempty tuple/list of distinct nonnegative Python IDs."""
        if value is None:
            return
        if not isinstance(value, (tuple, list)):
            raise TypeError('candle_site_ids must be a list/tuple of site IDs or None.')
        for site_id in value:
            cls._integer('candle site ID', site_id, 0)
        if not value or len(set(value)) != len(value):
            raise ValueError('candle_site_ids must be nonempty with distinct IDs.')
