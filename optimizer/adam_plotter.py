"""Read-only Adam monitoring: CI curves and per-parameter gradient heatmaps."""
import weakref

import torch

from .graphing_policy import GraphingPolicy
from .continuation_plots import (draw_ci_vs_p, draw_p_vs_epoch, merge_p_records,
                                 select_p, summary_records, validate_p_component,
                                 ci_zero_line, style_ci_zoom, validate_zoom_limits)


class AdamPlotter(GraphingPolicy):
    """Plot Adam's completed updates without evaluating the objective again.

    update_every controls redraws; gradient_every independently samples gradients.
    Draw the first completed update, multiples of update_every, and the final
    state of train(). Repeated train calls continue the same figure/data. A new
    optimizer starts a new monitoring run. display=False suppresses GUI/notebook
    output while retaining the figure for inspection/export.

    records: numeric update/observed-refresh points, including their actual p.
    pRecords: merged best-CI observations, including saved post-p-step summaries.
    gradientHistory: detached CPU vectors; gradientEpochs identifies their updates.
    parameterInfo: tensor names/shapes and flattened [start, stop) ranges.
    figure/axes: Matplotlib objects, created on first use. Gradient colors are
    pre-update dCI/dparameter, not Adam's scaled parameter displacement.
    """

    def __init__(self, *, update_every=10, gradient_every=1, ci_vs_epoch=True,
                 gradient_heatmap=True, ci_vs_p=False, p_vs_epoch=False,
                 zoomed_in=False, zoom_ci_limits=(-1e-5, 1e-5),
                 gradient_mode='magnitude', gradient_scale='log', p_component=None,
                 display=True):
        """Configure panels and sampling; reject invalid settings before training.

        Periods: positive Python ints (not bool). Panels/display: bool; at least
        one panel must be enabled. gradient_mode: magnitude or signed (real
        parameters only). gradient_scale: log or linear; signed/log is symmetric
        log. p panels require scalar model.problemConfig['p'], or p_component
        selecting a tuple/vector entry. display=False is useful for saved plots.
        CI vs p shows best CI at each recorded p: blue within-p training, orange
        p-change links/triangles, latest best as a star. pRecords can reconstruct
        earlier policy-driven p changes when attaching after training.
        zoomed_in: add a thin copy below each enabled CI plot, sharing its x axis
            and markers. zoom_ci_limits sets the finite near-zero CI interval;
            default (-1e-5, 1e-5), must contain zero. No extra CI evaluations.
        """
        for name, value in [('update_every', update_every), ('gradient_every', gradient_every)]:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
        panels = dict(ci_vs_epoch=ci_vs_epoch, gradient_heatmap=gradient_heatmap,
                      ci_vs_p=ci_vs_p, p_vs_epoch=p_vs_epoch)
        if any(not isinstance(value, bool) for value in [*panels.values(), zoomed_in, display]):
            raise TypeError('Panel settings and display must be bool.')
        if not any(panels.values()):
            raise ValueError('Enable at least one plot panel.')
        if gradient_mode not in ('magnitude', 'signed') or gradient_scale not in ('log', 'linear'):
            raise ValueError('Use gradient_mode=magnitude/signed and gradient_scale=log/linear.')
        validate_p_component(p_component)
        self.zoomed_in = zoomed_in
        self.zoom_ci_limits = validate_zoom_limits(zoom_ci_limits)
        self.update_every, self.gradient_every = update_every, gradient_every
        self.panels = {name: enabled for name, enabled in panels.items() if enabled}
        self.gradient_mode, self.gradient_scale = gradient_mode, gradient_scale
        self.p_component, self.display = p_component, display
        self.figure, self.axes = None, {}
        self.records, self.gradientHistory, self.gradientEpochs, self.parameterInfo = [], [], [], []
        self.renderCount = 0
        self._optimizer = None
        self._history_index, self._observed_version = 0, 0
        self.pRecords, self._summary_records, self._summary_index = [], [], 0
        self._dirty, self._last_render_epoch = False, None
        self._handle, self._colorbar, self._colorbar_axis = None, None, None
        self._inline = False
        self._gui = False
        self._gradient_dtype = torch.float64

    def start(self, optimizer):
        """Bind/validate a run; resume accumulated data on repeated train calls."""
        self._bind(optimizer)
        self._collect(optimizer)
        if self.records:
            self._draw(optimizer)

    def afterStep(self, optimizer):
        """Capture every completed update, then redraw only at the chosen interval.

        Read the history record for pre-continuation p/CI. If continuation has
        refreshed the objective, also record its cached current CI at the new p.
        Gradient snapshots are taken only at gradient_every epochs.
        """
        self._bind(optimizer)
        self._collect(optimizer)
        if self._last_render_epoch in (None, 0) or optimizer.epoch % self.update_every == 0:
            self._draw(optimizer)

    def finish(self, optimizer):
        """Flush the final state, even off the redraw interval; tolerate failed setup."""
        if self._optimizer is None or self._optimizer() is not optimizer:
            return
        self._collect(optimizer)
        self._draw(optimizer)

    @property
    def gradientMatrix(self):
        """Return a new CPU tensor [flattened parameter, sampled epoch].

        Columns correspond to gradientEpochs; None/unused gradients are NaN.
        These are detached values, never retained optimization graphs.
        """
        if self.gradientHistory:
            return torch.stack(self.gradientHistory, dim=1)
        count = self.parameterInfo[-1]['stop'] if self.parameterInfo else 0
        return torch.empty((count, 0), dtype=self._gradient_dtype)

    def _bind(self, optimizer):
        """Set parameter layout; reset monitoring data only when the optimizer changes."""
        if self._optimizer is not None and self._optimizer() is optimizer:
            return
        if optimizer.optimConfig.get('optimizerType') != 'Adam' or not hasattr(optimizer, 'lastGradients'):
            raise TypeError('AdamPlotter requires AdamOptimizer; other backends need their own policy.')
        if 'ci_vs_p' in self.panels or 'p_vs_epoch' in self.panels:
            self._select_p(getattr(optimizer.model, 'problemConfig', {}).get('p'))
        parameters = list(optimizer.model.getParams())
        if ('gradient_heatmap' in self.panels and self.gradient_mode == 'signed'
                and any(p.is_complex() for p in parameters)):
            raise ValueError('Signed heatmaps require real parameters; use magnitude for complex parameters.')
        self.parameterInfo = self._parameter_layout(optimizer.model, parameters)
        self._gradient_dtype = torch.complex128 if any(p.is_complex() for p in parameters) else torch.float64
        self.records, self.gradientHistory, self.gradientEpochs = [], [], []
        self._history_index, self._observed_version = 0, 0
        self.pRecords, self._summary_records, self._summary_index = [], [], 0
        self._last_render_epoch, self._dirty, self.renderCount = None, True, 0
        self._handle = None
        self._ensure_figure()
        self._optimizer = weakref.ref(optimizer)

    @staticmethod
    def _parameter_layout(model, parameters):
        """Map getParams order to named tensor blocks and scalar index ranges."""
        names = getattr(model, 'parameterNames', None)
        if names is None:
            module = getattr(model, 'model', model)
            named = {id(p): name for name, p in module.named_parameters()} if isinstance(module, torch.nn.Module) else {}
            names = [named.get(id(p), f'parameter_{index}') for index, p in enumerate(parameters)]
        if len(names) != len(parameters):
            raise ValueError('parameterNames must match getParams() order and count.')
        result, offset = [], 0
        for name, parameter in zip(names, parameters):
            stop = offset + parameter.numel()
            result.append(dict(name=name, shape=tuple(parameter.shape), start=offset, stop=stop))
            offset = stop
        return result

    def _collect(self, optimizer):
        """Copy numeric records and sample the latest successful pre-update gradients."""
        for row in optimizer.history[self._history_index:]:
            self.records.append({**row, 'event': 'update'})
            self._observed_version = max(self._observed_version, row['objective_version'])
            self._dirty = True
        self._history_index = len(optimizer.history)
        if optimizer.objectiveVersion > self._observed_version and optimizer.currentValue is not None:
            self.records.append(dict(epoch=optimizer.epoch, objective_version=optimizer.objectiveVersion,
                                     p=optimizer.currentP, objective=optimizer.currentValue,
                                     best_objective=optimizer.bestValue, event='refresh'))
            self._observed_version = optimizer.objectiveVersion
            self._dirty = True
        if 'ci_vs_p' in self.panels or 'p_vs_epoch' in self.panels:
            history = getattr(optimizer, 'continuationHistory', ())
            incoming = summary_records(history[self._summary_index:])
            self._summary_records.extend(incoming)
            self._summary_index = len(history)
            self._dirty = self._dirty or bool(incoming)
        if 'gradient_heatmap' not in self.panels or optimizer.epoch % self.gradient_every:
            return
        if optimizer.lastGradients is None or (self.gradientEpochs and self.gradientEpochs[-1] == optimizer.epoch):
            return
        flat = torch.full((self.parameterInfo[-1]['stop'],), float('nan'), dtype=self._gradient_dtype)
        if len(optimizer.lastGradients) != len(self.parameterInfo):
            raise ValueError('Gradient count changed during monitoring.')
        for info, gradient in zip(self.parameterInfo, optimizer.lastGradients):
            if gradient is not None:
                if tuple(gradient.shape) != info['shape']:
                    raise ValueError('Parameter shapes changed during monitoring.')
                flat[info['start']:info['stop']].copy_(gradient.detach().reshape(-1))
        self.gradientHistory.append(flat)
        self.gradientEpochs.append(optimizer.epoch)
        self._dirty = True

    def _select_p(self, value, allow_missing=False):
        """Select a finite scalar p; vector/tuple p requires an explicit component."""
        return select_p(value, self.p_component, allow_missing=allow_missing)

    def _ensure_figure(self):
        """Create one figure; notebook display updates reuse a single display id."""
        if self.figure is not None:
            return
        import matplotlib
        import matplotlib.pyplot as plt
        try:
            from IPython import get_ipython
            shell = get_ipython()
        except ImportError:
            shell = None
        self._inline = shell is not None and ('inline' in matplotlib.get_backend().lower()
                                              or hasattr(shell, 'kernel'))
        backend = matplotlib.get_backend().lower()
        self._gui = not self._inline and 'inline' not in backend and backend not in (
            'agg', 'pdf', 'ps', 'svg', 'pgf', 'cairo', 'template')
        columns = 2 if 'gradient_heatmap' in self.panels else 1
        rows = []
        for name in self.panels:
            rows.append((name, 3.2))
            if self.zoomed_in and name in ('ci_vs_epoch', 'ci_vs_p'):
                rows.append((name+'_zoom', 1.3))
        self.figure = plt.figure(figsize=(11, sum(height for _, height in rows)), constrained_layout=True)
        grid = self.figure.add_gridspec(len(rows), columns, height_ratios=[height for _, height in rows],
                                       width_ratios=[1, 0.035] if columns == 2 else [1])
        for index, (name, _) in enumerate(rows):
            parent = self.axes[name[:-5]] if name.endswith('_zoom') else None
            self.axes[name] = self.figure.add_subplot(grid[index, 0], sharex=parent)
            if name == 'gradient_heatmap':
                self._colorbar_axis = self.figure.add_subplot(grid[index, 1])
        if self._inline:
            plt.close(self.figure)  # Prevent a second automatic inline figure.

    def _points(self):
        """Include the first update's initial CI without another objective evaluation."""
        if self.records and self.records[0]['event'] == 'update':
            first = self.records[0]
            return [dict(epoch=first['epoch'] - 1, p=first.get('p'),
                         objective=first['objective_before'], best_objective=first['objective_before'],
                         objective_version=first['objective_version'], event='initial')] + self.records
        return self.records

    def _series(self, x_name, y_name, break_versions=False):
        """Build a curve; break best-score lines when the objective version changes."""
        xs, ys, version = [], [], None
        for row in self._points():
            if break_versions and version is not None and version != row['objective_version']:
                xs.append(float('nan'))
                ys.append(float('nan'))
            xs.append(self._select_p(row.get('p'), allow_missing=True) if x_name == 'p' else row[x_name])
            ys.append(self._select_p(row.get('p'), allow_missing=True) if y_name == 'p' else row[y_name])
            version = row['objective_version']
        return xs, ys

    def _draw(self, optimizer):
        """Render a changed frame; publish in place without clearing tqdm or cell output."""
        if not self._dirty:
            return
        from matplotlib.ticker import MaxNLocator
        if 'ci_vs_p' in self.panels or 'p_vs_epoch' in self.panels:
            self.pRecords = merge_p_records(self._points(), self._summary_records)
        for name, axis in self.axes.items():
            if name.endswith('_zoom'):
                continue
            axis.clear()
            if name == 'gradient_heatmap':
                self._draw_gradients(axis)
            elif name == 'ci_vs_p':
                draw_ci_vs_p(axis, self.pRecords, component=self.p_component)
            elif name == 'p_vs_epoch':
                draw_p_vs_epoch(axis, self.pRecords, component=self.p_component)
            else:
                self._draw_ci_epoch(axis)
            if name != 'ci_vs_p':
                axis.set_xlim(0, max(1, optimizer.epoch + 0.5))
                axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        for name in ('ci_vs_epoch', 'ci_vs_p'):
            if name+'_zoom' not in self.axes:
                continue
            axis = self.axes[name+'_zoom']
            axis.clear()
            if name == 'ci_vs_p':
                draw_ci_vs_p(axis, self.pRecords, component=self.p_component)
            else:
                self._draw_ci_epoch(axis)
            axis.set_xlim(self.axes[name].get_xlim())
            style_ci_zoom(axis, self.zoom_ci_limits)
        self.figure.canvas.draw()
        self._publish()
        self.renderCount += 1
        self._last_render_epoch, self._dirty = optimizer.epoch, False

    def _draw_ci_epoch(self, axis):
        """Render the same CI series for the overview and near-zero strip."""
        axis.plot(*self._series('epoch', 'objective'), label='Current CI')
        axis.plot(*self._series('epoch', 'best_objective', break_versions=True),
                  '--', label='Best CI at current p')
        axis.set(xlabel='Epoch', ylabel='CI (bits)', title='CI vs epoch')
        if self.records:
            axis.legend(loc='best')
        ci_zero_line(axis)
        axis.grid(alpha=.25)

    def _draw_gradients(self, axis):
        """Raster heatmap: one row per scalar parameter, zero vs unused kept distinct."""
        from matplotlib.colors import LogNorm, Normalize, SymLogNorm
        import matplotlib.pyplot as plt
        axis.set(xlabel='Epoch (gradient used for update)', ylabel='Flattened parameters',
                 title=f'CI gradients: {self.gradient_mode}, {self.gradient_scale} colors')
        if not self.gradientHistory:
            axis.text(0.5, 0.5, 'No gradient samples yet', ha='center', transform=axis.transAxes)
            self._colorbar_axis.set_visible(False)
            return
        self._colorbar_axis.set_visible(True)
        matrix = self.gradientMatrix
        # Leave blank columns for any periods when this monitor was detached.
        count = (self.gradientEpochs[-1] - self.gradientEpochs[0]) // self.gradient_every + 1
        if count != matrix.shape[1]:
            filled = torch.full((matrix.shape[0], count), float('nan'), dtype=matrix.dtype)
            for index, epoch in enumerate(self.gradientEpochs):
                filled[:, (epoch - self.gradientEpochs[0]) // self.gradient_every] = matrix[:, index]
            matrix = filled
        values = matrix.abs() if self.gradient_mode == 'magnitude' else matrix
        finite = values[torch.isfinite(values)]
        limit = float(finite.abs().max()) if finite.numel() else 0.0
        limit = limit or 1.0
        if self.gradient_mode == 'signed':
            norm = (SymLogNorm(linthresh=max(limit * 1e-3, 1e-300), vmin=-limit, vmax=limit)
                    if self.gradient_scale == 'log' else Normalize(-limit, limit))
            cmap = plt.get_cmap('coolwarm').copy()
        elif self.gradient_scale == 'log':
            positive = finite[finite > 0]
            minimum = float(positive.min()) if positive.numel() else 1e-12
            maximum = float(positive.max()) if positive.numel() else 1.0
            norm = LogNorm(minimum, maximum if maximum > minimum else minimum * 10)
            values = values.clamp_min(minimum)  # Computed zeros use the lowest color.
            cmap = plt.get_cmap('viridis').copy()
        else:
            norm, cmap = Normalize(0, limit), plt.get_cmap('viridis').copy()
        cmap = cmap.with_extremes(bad='lightgray')  # None is distinct from computed zero.
        half_width = self.gradient_every / 2
        image = axis.imshow(values.numpy(), origin='lower', aspect='auto', interpolation='nearest',
                            extent=(self.gradientEpochs[0] - half_width, self.gradientEpochs[-1] + half_width,
                                    0, values.shape[0]), cmap=cmap, norm=norm)
        axis.set_yticks([(info['start'] + info['stop']) / 2 for info in self.parameterInfo])
        axis.set_yticklabels([f"{info['name']} [{info['start']}:{info['stop']})" for info in self.parameterInfo], fontsize=8)
        for info in self.parameterInfo[1:]:
            axis.axhline(info['start'], color='white', alpha=0.6, linewidth=0.5)
        if self._colorbar is None:
            self._colorbar = self.figure.colorbar(image, cax=self._colorbar_axis)
        else:
            self._colorbar.update_normal(image)
        self._colorbar.set_label('abs(dCI/dparameter)' if self.gradient_mode == 'magnitude' else 'dCI/dparameter')

    def _publish(self):
        """One notebook display handle, or one interactive Matplotlib window; headless stays quiet."""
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
