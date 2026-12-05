"""Shared, read-only continuation plots for Adam, PSO and Bees."""
from math import isfinite
from numbers import Real

import torch


def validate_p_component(component):
    """Require an optional nonnegative Python index; bool is not an index here."""
    if component is not None and (isinstance(component, bool)
                                  or not isinstance(component, int) or component < 0):
        raise ValueError('p_component must be a nonnegative integer or None.')


def validate_zoom_limits(limits):
    """Require a finite CI interval containing zero; used only by the thin zoom panels."""
    if not isinstance(limits, (tuple, list)) or len(limits) != 2:
        raise TypeError('zoom_ci_limits must be a (low, high) pair.')
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in limits):
        raise TypeError('zoom_ci_limits must contain real numbers.')
    low, high = map(float, limits)
    if not all(map(isfinite, (low, high))) or low >= high or not low <= 0 <= high:
        raise ValueError('zoom_ci_limits must be finite, ordered, and contain zero.')
    return low, high


def ci_zero_line(axis, *, include_zero=True):
    """Add an opaque zero reference; automatic CI views include it in their range."""
    if include_zero:
        low, high = axis.get_ylim()
        padding = .025*max(high-low, abs(low), abs(high), 1e-12)
        axis.set_ylim(min(low, -padding), max(high, padding))
    axis.axhline(0, color='#202a35', linewidth=1.1, alpha=1, zorder=4, label='_ci_zero')


def style_ci_zoom(axis, limits):
    """Keep the same plotted observations and styles; change only the CI view and labels."""
    if axis.get_legend() is not None:
        axis.get_legend().remove()
    for text in axis.texts:
        if text.get_rotation():
            text.set_visible(False)  # Keep p-change markers; long vertical labels stay in the overview.
    axis.set_title('')
    axis.set_title('CI near zero', loc='left', fontsize=9)
    axis.set(xlabel='', ylabel='CI')
    axis.set_yticks(sorted({limits[0], 0., limits[1]}))
    axis.set_ylim(*limits)
    axis.tick_params(labelsize=8)
    axis.yaxis.label.set_size(8)
    axis.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useOffset=False)
    axis.yaxis.get_offset_text().set_size(8)


def select_p(value, component=None, *, allow_missing=False):
    """Extract one finite p coordinate without keeping a Torch graph."""
    if value is None:
        if allow_missing:
            return float('nan')
        raise ValueError("p panels require model.problemConfig['p'].")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        value = float(value) if value.ndim == 0 else value.reshape(-1).tolist()
    if isinstance(value, (tuple, list)):
        if component is None or component >= len(value):
            raise ValueError('Choose a valid p_component for tuple/vector p.')
        value = value[component]
    elif component not in (None, 0):
        raise ValueError('Scalar p has only component 0.')
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError('p must be a finite real number for plotting.')
    return float(value)


def summary_records(summaries):
    """Copy compact policy observations, including exact post-p-step best CI."""
    return [dict(epoch=row.epoch, p=row.p, best_objective=row.ci,
                 objective_version=row.objective_version,
                 event='refresh' if row.event == 'p_step' else row.event) for row in summaries]


def merge_p_records(records, summaries):
    """Merge scored observations by epoch/version/event, preserving chronological p stages.

    Policy summaries recover post-change best CI even when an Adam monitor is
    attached later. They never invent unrecorded current-model or population CI.
    Each best score stays paired with the p at which it was actually evaluated.
    """
    fields = ('epoch', 'p', 'best_objective', 'objective_version', 'event')
    merged = {}
    for row in [*records, *summaries]:
        point = {key: row[key] for key in fields}
        merged[(point['epoch'], point['objective_version'], point['event'])] = point
    order = {'initial': 0, 'update': 1, 'refresh': 2}
    return sorted(merged.values(), key=lambda row: (row['epoch'], row['objective_version'], order[row['event']]))


def _signed_best_points(axis, points, *, color, marker, size, label, negative_label, hollow=False):
    """Keep the phase color; use x whenever a best CI observation is negative."""
    for negative in (False, True):
        selected = [point for point in points if (point[1] < 0) == negative]
        if not selected:
            continue
        options = dict(s=max(size, 18) if negative else size,
                       marker='x' if negative else marker,
                       label=negative_label if negative else label, zorder=4)
        if negative:
            options.update(color=color, linewidths=.9)
        elif hollow:
            options.update(facecolors='white', edgecolors=color, linewidths=.8)
        else:
            options.update(color=color, linewidths=0)
        axis.scatter(*zip(*selected), **options)


def draw_ci_vs_p(axis, records, *, component=None, population=(), sample_key=None,
                 sample_ids_key=None, site_color=None, ci_limits=None):
    """Draw fixed-p best CI, explicit p-change links, and optional recorded population samples.

    Blue segments connect observations only within the SAME p/objective version.
    Orange dashed segments connect known before/after scores at a p-change epoch.
    Thus a sloping orange link shows a changed problem, not an optimizer update.
    No interpolation, aggregation over epochs, or objective evaluation is done.
    """
    from matplotlib.collections import LineCollection
    axis.clear()
    axis.set(title='CI vs p', xlabel='p', ylabel='CI (bits)')
    axis.ticklabel_format(axis='x', style='plain', useOffset=False)
    if sample_key:
        xs, scores, colors = [], [], []
        for row in population:
            p = select_p(row['p'], component, allow_missing=True)
            if not isfinite(p):
                continue
            values = row[sample_key].tolist()
            xs.extend([p]*len(values))
            scores.extend(values)
            if sample_ids_key:
                colors.extend(site_color(site) for site in row[sample_ids_key].tolist())
        if scores:
            axis.scatter(xs, scores, c=colors if sample_ids_key else '#7695b1', s=7,
                         alpha=.25, linewidths=0, rasterized=True, label='Population samples', zorder=1)
    points = [(row, select_p(row['p'], component, allow_missing=True)) for row in records]
    points = [(row, p) for row, p in points if isfinite(p)]
    fixed, changes, before, after = [], [], [], []
    for (old, old_p), (new, new_p) in zip(points, points[1:]):
        segment = [(old_p, old['best_objective']), (new_p, new['best_objective'])]
        if old_p == new_p and old['objective_version'] == new['objective_version']:
            fixed.append(segment)
        elif new_p != old_p and new['event'] == 'refresh' and old['epoch'] == new['epoch']:
            changes.append(segment)
            before.append(segment[0])
            after.append(segment[1])
    if points:
        axis.add_collection(LineCollection(fixed, colors='#2477b3', linewidths=1.2,
                                          label='Best CI at fixed p', zorder=3))
        _signed_best_points(axis, [(p, row['best_objective']) for row, p in points],
                            color='#2477b3', marker='o', size=10,
                            label='_best_ci_points', negative_label='Best CI < 0')
        if changes:
            axis.add_collection(LineCollection(changes, colors='#d27a22', linewidths=1.1,
                                              linestyles='--', label='p change', zorder=3))
            _signed_best_points(axis, before, color='#d27a22', marker='o', size=22, hollow=True,
                                label='_before_p_change', negative_label='_before_p_change_negative')
            _signed_best_points(axis, after, color='#d27a22', marker='v', size=24,
                                label='After p change', negative_label='_after_p_change_negative')
        latest, p = points[-1]
        negative = latest['best_objective'] < 0
        options = dict(marker='x', linewidths=1.5) if negative else dict(
            marker='*', edgecolors='white', linewidths=.6)
        axis.scatter([p], [latest['best_objective']], s=90, color='#202a35',
                     label=f"Latest best (epoch {latest['epoch']})", zorder=5, **options)
        axis.legend(loc='best', fontsize=8, ncol=2)
    else:
        axis.text(.5, .5, 'No scored p observations yet', ha='center', transform=axis.transAxes)
    if ci_limits is not None:
        axis.set_ylim(*ci_limits)
    ci_zero_line(axis, include_zero=ci_limits is None)
    axis.grid(alpha=.18)


def highest_positive_p(records, component=None):
    """Highest observed p with best CI > 0; ties use its last positive observation."""
    positive = []
    for row in records:
        p = select_p(row['p'], component, allow_missing=True)
        if isfinite(p) and row['best_objective'] > 0:
            positive.append(dict(epoch=row['epoch'], p=p, ci=row['best_objective']))
    if not positive:
        return None
    return max(enumerate(positive), key=lambda item: (item[1]['p'], item[0]))[1]


def draw_p_vs_epoch(axis, records, *, component=None):
    """Show the recorded p schedule, retaining before/after changes at the same epoch."""
    axis.clear()
    axis.set(title='p vs epoch', xlabel='Epoch', ylabel='p')
    points = [(row['epoch'], select_p(row['p'], component, allow_missing=True)) for row in records]
    points = [(epoch, p) for epoch, p in points if isfinite(p)]
    threshold = highest_positive_p(records, component)
    if points:
        axis.step(*zip(*points), where='post', color='#2477b3')
        changes = [point for previous, point in zip(points, points[1:]) if point[1] != previous[1]]
        if threshold is not None:
            changes = [point for point in changes if point != (threshold['epoch'], threshold['p'])]
        if changes:
            axis.scatter(*zip(*changes), s=18, marker='v', color='#d27a22', zorder=3)
    if threshold is not None:
        axis.scatter([threshold['epoch']], [threshold['p']], marker='o', s=85,
                     facecolors='none', edgecolors='#dc2626', linewidths=1.6, zorder=5,
                     label='Highest p with CI > 0')
        axis.legend(loc='best', fontsize=8)
    axis.ticklabel_format(axis='y', style='plain', useOffset=False)
    axis.grid(alpha=.18)
