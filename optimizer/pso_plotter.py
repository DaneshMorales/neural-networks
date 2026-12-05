"""Read-only PSO monitoring: CI distributions and mean-weight/variance bands."""
from copy import deepcopy
from math import isfinite
from numbers import Real
import weakref

import torch

from .graphing_policy import GraphingPolicy
from .continuation_plots import (draw_ci_vs_p, draw_p_vs_epoch, merge_p_records,
                                 select_p, summary_records, validate_p_component,
                                 ci_zero_line, style_ci_zoom, validate_zoom_limits)


class PSOPlotter(GraphingPolicy):
    """Display PSO history without evaluating CI or changing optimizer state.

    Main panel: epoch versus CI, with every particle counted in a per-epoch
    histogram and the best CI curve overlaid. Optional trajectories retain particle
    identities. Secondary panel: flattened parameter versus epoch; color is mean
    weight, vertical band thickness is variance across particles (denominator N).
    best_weight_background=True colors each row/epoch by the best-so-far model's
    weight, behind the mean/variance band, using the same weight color scale.

    records: independent CPU copies of plot fields, including initial/refresh events.
    pRecords: merged best-CI/p observations, including saved continuation summaries.
    parameterInfo: named tensor shapes and flattened ranges from PSOOptimizer.
    visibleParameters/pageCount: displayed global indices and available page count.
    ciDensity/ciBinEdges/ciEpochs: last-rendered fraction per CI bin and its coordinates.
    weightLimits/varianceLimit: last-rendered color/thickness scales.
    figure/axes/renderCount: Matplotlib figure, named panels, and completed redraws.
    """

    def __init__(self, *, update_every=10, ci_distribution=True,
                 particle_trajectories=False, ci_bins=60, ci_limits=None,
                 ci_vs_p=False, p_vs_epoch=False, p_component=None,
                 zoomed_in=False, zoom_ci_limits=(-1e-5, 1e-5),
                 weight_bands=True, best_weight_background=False,
                 parameter_tensor=None, parameter_range=None,
                 parameters_per_page=24, parameter_page=0, weight_limits=None,
                 variance_limit=None, display=True):
        """Configure redraws, panels, and the displayed parameter selection.

        Intervals: positive Python ints; ci_bins >= 2; page is zero-based.
        parameters_per_page is a positive Python int or None. None disables
        paging and shows the entire filtered selection; only page 0 is valid.
        Toggles require bool, with at least one panel enabled. Limits are finite
        ordered (low, high) pairs; variance_limit is positive or None (automatic).
        best_weight_background is bool; it affects only the weight-band panel.
        False keeps the plain background. True reads recorded best_position,
        including historical incumbents, rather than the best current particle.
        parameter_tensor is an exact tensor name or None. parameter_range is a
        GLOBAL flat [start, stop) integer range intersected with that tensor.
        Bounds/names/page are checked when binding, before train() takes a step.
        ci_vs_p: show every recorded particle CI at its actual p, with best-CI
            training segments, explicit p-change links, and a latest-best star.
        p_vs_epoch: show the recorded p schedule. Both default False, share
            update_every, and require scalar p or a valid p_component index.
            ci_limits applies to both CI panels. No extra CI evaluations.
        zoomed_in: add a thin copy below each enabled CI panel, sharing its x axis
            and plotted data. zoom_ci_limits defaults to (-1e-5, 1e-5) and must
            be a finite ordered interval containing zero. Defaults to False.

        Draw the first update, multiples of update_every, and the final state.
        Record every epoch independently of redraws. Repeated train calls resume
        the same figure/data; a different optimizer starts a new monitoring run.
        display=False retains rendering/export without notebook or GUI output.
        """
        for name, value, minimum in [('update_every', update_every, 1), ('ci_bins', ci_bins, 2),
                                     ('parameter_page', parameter_page, 0)]:
            self._integer(name, value, minimum)
        if parameters_per_page is not None:
            self._integer('parameters_per_page', parameters_per_page, 1)
        elif parameter_page != 0:
            raise ValueError('parameter_page must be 0 when parameters_per_page=None.')
        for value in [ci_distribution, particle_trajectories, weight_bands, best_weight_background,
                      ci_vs_p, p_vs_epoch, zoomed_in, display]:
            if not isinstance(value, bool):
                raise TypeError('Panel toggles and display must be bool.')
        if not any([ci_distribution, particle_trajectories, weight_bands, ci_vs_p, p_vs_epoch]):
            raise ValueError('Enable at least one PSO plot panel.')
        self._validate_selection(parameter_tensor, parameter_range)
        validate_p_component(p_component)
        self.zoomed_in = zoomed_in
        self.zoom_ci_limits = validate_zoom_limits(zoom_ci_limits)
        self.ci_vs_p, self.p_vs_epoch, self.p_component = ci_vs_p, p_vs_epoch, p_component
        self.pRecords, self._summary_records, self._summary_index = [], [], 0
        self.update_every, self.ci_bins = update_every, ci_bins
        self.ci_distribution, self.particle_trajectories = ci_distribution, particle_trajectories
        self.weight_bands, self.display = weight_bands, display
        self.best_weight_background = best_weight_background
        self.ci_limits = self._limits('ci_limits', ci_limits)
        self.weight_limits = self._limits('weight_limits', weight_limits)
        if variance_limit is not None:
            if isinstance(variance_limit, bool) or not isinstance(variance_limit, Real):
                raise TypeError('variance_limit must be a positive real number or None.')
            if not isfinite(variance_limit) or variance_limit <= 0:
                raise ValueError('variance_limit must be positive and finite.')
            variance_limit = float(variance_limit)
        self.variance_limit = variance_limit
        self.parameter_tensor = parameter_tensor
        self.parameter_range = None if parameter_range is None else tuple(parameter_range)
        self.parameters_per_page, self.parameter_page = parameters_per_page, parameter_page
        self.records, self.parameterInfo, self.visibleParameters = [], [], []
        self._selected = []
        self.figure, self.axes, self.renderCount = None, {}, 0
        self.ciDensity, self.ciBinEdges, self.ciEpochs = torch.empty((0, ci_bins)), None, []
        self.weightLimits, self.varianceLimit = None, None
        self._optimizer, self._handle = None, None
        self._history_index, self._refresh_index, self._initial_seen = 0, 0, False
        self._dirty, self._last_render_epoch, self._epoch = False, None, 0
        self._colorbar_axes, self._colorbars = {}, {}
        self._band_key = self._grid = None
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

    def _bind(self, optimizer):
        """Read PSO metadata; reset plot data only when the optimizer instance changes."""
        if self._optimizer is not None and self._optimizer() is optimizer:
            return
        if optimizer.optimConfig.get('optimizerType') != 'PSO' or not hasattr(optimizer, 'refreshHistory'):
            raise TypeError('PSOPlotter requires PSOOptimizer.')
        if self.ci_vs_p or self.p_vs_epoch:
            select_p(getattr(optimizer.model, 'problemConfig', {}).get('p'), self.p_component)
        info = deepcopy(optimizer.parameterInfo)
        selected, visible = self._selection(info, self.parameter_tensor, self.parameter_range, self.parameter_page)
        self.parameterInfo, self._selected, self.visibleParameters = info, selected, visible
        self.records = []
        self.pRecords, self._summary_records, self._summary_index = [], [], 0
        self._history_index, self._refresh_index, self._initial_seen = 0, 0, False
        self._dirty, self._last_render_epoch, self._epoch = True, None, optimizer.epoch
        self.renderCount, self._handle = 0, None
        self.weightLimits, self.varianceLimit = None, None
        self._create_figure()
        self._optimizer = weakref.ref(optimizer)

    def _collect(self, optimizer):
        """Copy only plotting fields; keep original p/version on every score snapshot."""
        incoming = []
        if optimizer.initialState is not None and not self._initial_seen:
            incoming.append(optimizer.initialState)
            self._initial_seen = True
        incoming.extend(optimizer.history[self._history_index:])
        incoming.extend(optimizer.refreshHistory[self._refresh_index:])
        for row in incoming:
            point = {key: row[key] for key in ('epoch', 'event', 'objective_version', 'p', 'best_objective')}
            fields = ['particle_objectives']
            if self.weight_bands:
                fields.extend(['parameter_mean', 'parameter_variance'])
                if self.best_weight_background:
                    fields.append('best_position')
            point.update({key: row[key].detach().cpu().clone() for key in fields})
            self.records.append(point)
        if incoming:
            order = {'initial': 0, 'update': 1, 'refresh': 2}
            self.records.sort(key=lambda row: (row['epoch'], row['objective_version'], order[row['event']]))
            self._dirty = True
        self._history_index, self._refresh_index = len(optimizer.history), len(optimizer.refreshHistory)
        self._epoch = optimizer.epoch
        if self.ci_vs_p or self.p_vs_epoch:
            history = getattr(optimizer, 'continuationHistory', ())
            summaries = summary_records(history[self._summary_index:])
            self._summary_records.extend(summaries)
            self._summary_index = len(history)
            self._dirty = self._dirty or bool(summaries)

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

    def _create_figure(self):
        """Create one figure and display target; import Matplotlib only when attached."""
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
        heights = self._panel_heights()
        self.figure = plt.figure(figsize=(11.5, sum(heights)), constrained_layout=True)
        self._grid = self.figure.add_gridspec(len(heights), 2, width_ratios=[1, 0.035], height_ratios=heights)
        row = 0
        if self.ci_distribution or self.particle_trajectories:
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
            self._band_key = self.figure.add_subplot(self._grid[row + 1, 0])
        if self._inline:
            plt.close(self.figure)  # Prevent a second automatic inline figure.

    def _panel_heights(self):
        """Reserve enough vertical space per visible parameter row, including on short pages."""
        heights = [3.3] if self.ci_distribution or self.particle_trajectories else []
        if heights and self.zoomed_in:
            heights.append(1.3)
        if self.ci_vs_p:
            heights.append(3.3)
            if self.zoomed_in:
                heights.append(1.3)
        if self.p_vs_epoch:
            heights.append(2.0)
        if self.weight_bands:
            heights.extend([max(2.4, 0.19 * len(self.visibleParameters)), 0.55])
        return heights

    def _draw(self):
        """Render changed data/view and publish through the same notebook display id."""
        if not self._dirty:
            return
        from matplotlib.ticker import MaxNLocator
        heights = self._panel_heights()
        self.figure.set_size_inches(11.5, sum(heights), forward=True)
        self._grid.set_height_ratios(heights)
        latest = self._latest_rows()
        if self.ci_vs_p or self.p_vs_epoch:
            self.pRecords = merge_p_records(self.records, self._summary_records)
        for name, axis in self.axes.items():
            if name.endswith('_zoom'):
                continue
            axis.clear()
            if name == 'ci':
                self._draw_ci(axis, latest)
            elif name == 'ci_vs_p':
                draw_ci_vs_p(axis, self.pRecords, component=self.p_component, population=self.records,
                             sample_key='particle_objectives', ci_limits=self.ci_limits)
            elif name == 'p_vs_epoch':
                draw_p_vs_epoch(axis, self.pRecords, component=self.p_component)
            else:
                self._draw_weights(axis, latest)
            if name != 'ci_vs_p':
                axis.set_xlim(-0.5, max(0.5, self._epoch + 0.5))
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
                             sample_key='particle_objectives', ci_limits=self.ci_limits)
            axis.set_xlim(self.axes[name].get_xlim())
            style_ci_zoom(axis, self.zoom_ci_limits)
        self.figure.canvas.draw()
        self._publish()
        self.renderCount += 1
        self._last_render_epoch, self._dirty = self._epoch, False

    def _draw_ci(self, axis, latest, *, colorbar=True):
        """Draw CI/best curves; the zoom uses colorbar=False to keep the overview's scale."""
        from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
        import matplotlib.pyplot as plt
        axis.set(title='Swarm CI distribution and best CI', ylabel='CI (bits)')
        if colorbar:
            self._colorbar_axes['ci'].set_visible(self.ci_distribution and bool(latest))
        if not latest:
            axis.text(0.5, 0.5, 'No CI samples yet', ha='center', transform=axis.transAxes)
            self.ciDensity, self.ciBinEdges, self.ciEpochs = torch.empty((0, self.ci_bins)), None, []
            ci_zero_line(axis, include_zero=self.ci_limits is None)
            return
        if self.ci_distribution:
            values = torch.cat([row['particle_objectives'] for row in self.records])
            low = min(float(values.min()), min(row['best_objective'] for row in self.records))
            high = max(float(values.max()), max(row['best_objective'] for row in self.records))
            padding = max((high - low) * 0.025, max(abs(low), abs(high)) * 0.01, 1e-12)
            low, high = self.ci_limits or (low - padding, high + padding)
            self.ciBinEdges = torch.linspace(low, high, self.ci_bins + 1, dtype=torch.float64)
            self.ciEpochs = list(range(latest[0]['epoch'], latest[-1]['epoch'] + 1))
            self.ciDensity = torch.full((len(self.ciEpochs), self.ci_bins), float('nan'), dtype=torch.float64)
            count = latest[0]['particle_objectives'].numel()
            for row in latest:
                histogram = torch.histogram(row['particle_objectives'], bins=self.ciBinEdges).hist
                self.ciDensity[row['epoch'] - self.ciEpochs[0]] = histogram / count
            colors = self.ciDensity.T.masked_fill(self.ciDensity.T == 0, float('nan'))
            # A single-particle bin is visibly pale blue; empty bins are white.
            palette = plt.get_cmap('Blues')(torch.linspace(0.22, 1, 256).numpy())
            cmap = LinearSegmentedColormap.from_list('swarm_density', palette).with_extremes(bad='white')
            norm = LogNorm(1 / count, 1) if count > 1 else Normalize(0, 1)
            x_edges = torch.arange(self.ciEpochs[0] - 0.5, self.ciEpochs[-1] + 1.5, dtype=torch.float64)
            image = axis.pcolormesh(x_edges.numpy(), self.ciBinEdges.numpy(), colors.numpy(),
                                   shading='flat', cmap=cmap, norm=norm, rasterized=True)
            if colorbar:
                self._colorbar('ci', image, 'Swarm fraction per CI bin')
            axis.set_ylim(low, high)
        epochs, best, particles = [], [], []
        version = None
        for row in self.records:
            if version is not None and row['objective_version'] != version:
                epochs.append(float('nan'))
                best.append(float('nan'))
                if self.particle_trajectories:
                    particles.append(torch.full_like(row['particle_objectives'], float('nan')))
                axis.axvline(row['epoch'], color='0.45', linestyle=':', linewidth=0.8)
                axis.text(row['epoch'], 0.98, f"p={row['p']}", rotation=90, va='top',
                          transform=axis.get_xaxis_transform(), fontsize=7, color='0.4')
            epochs.append(row['epoch'])
            best.append(row['best_objective'])
            if self.particle_trajectories:
                particles.append(row['particle_objectives'])
            version = row['objective_version']
        if self.particle_trajectories:
            axis.plot(epochs, torch.stack(particles).numpy(), color='#4c647a', alpha=0.16, linewidth=0.5)
        axis.plot(epochs, best, color='#d97706', linewidth=1.6, marker='.', markersize=3, label='Best CI')
        ci_zero_line(axis, include_zero=self.ci_limits is None)
        axis.legend(loc='best')
        axis.grid(alpha=0.12)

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
            ratio = (variances[:, index] / self.varianceLimit).clamp(0, 1) if self.varianceLimit else variances[:, index] * 0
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
                    axis.step(epochs.numpy(), edge.numpy(), where='mid', color='white', linewidth=1.05, zorder=2)
                    axis.step(epochs.numpy(), edge.numpy(), where='mid', color='#414957', linewidth=0.28, zorder=3)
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
