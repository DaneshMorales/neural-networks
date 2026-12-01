"""Schedule CI attempts and render the existing scalar/plot record format."""

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from ci_reporting import atomic_text, write_comparison


HERE = Path(__file__).resolve().parent
ACTIVE = {}
CELL_ERRORS = []
LOCK = threading.Lock()
STYLE = ('<style>body{font:16px system-ui;max-width:1500px;margin:2em auto;padding:0 1em;'
         'color:#172a3c}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}'
         'th,td{padding:.4em;border-bottom:1px solid #dbe2e8;text-align:left}img{max-width:100%}'
         'thead{background:#edf2f7}.number{text-align:right;white-space:nowrap}'
         '.text{min-width:100px;max-width:260px}tbody tr:nth-child(even){background:#f7f9fb}'
         'summary{cursor:pointer;margin:.7em 0}.winner{border-left:4px solid #bd8b00;padding-left:1em}'
         '.active{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:1em}'
         'article{border:1px solid #dbe2e8;padding:1em;border-radius:8px}.scroll{overflow:auto}</style>')


def collect(settings):
    """Read completed scalar results, winning metadata and task-local errors."""
    results, winners, failures = [], [], []
    for family in settings['families']:
        for target in settings['comparison_targets']:
            directory = Path(target['data_root']) / family / target['key'] / f"n{target['n']}"
            metadata = directory / 'best.json'
            if metadata.exists():
                winners.append(dict(json.loads(metadata.read_text()), family=family,
                                    target=target))
            for seed in settings['seeds']:
                attempt = directory / f'seed{seed}'
                if (attempt / 'result.json').exists():
                    results.append(json.loads((attempt / 'result.json').read_text()))
                elif (attempt / 'error.json').exists():
                    failures.append(f"{family}/{target['key']}/n{target['n']}/seed{seed}")
    return results, winners, failures


def charts(settings, winners, plt):
    """Plot best fixed-p CI/n against n, alongside the paper's reported rates."""
    for channel in sorted({target['channel'] for target in settings['comparison_targets']}):
        keys = sorted({target['key'] for target in settings['comparison_targets']
                       if target['channel'] == channel})
        columns = min(2, len(keys))
        rows = (len(keys)+columns-1)//columns
        fig, axes = plt.subplots(rows, columns, figsize=(7*columns, 4.8*rows),
                                 squeeze=False, constrained_layout=True)
        for axis, key in zip(axes.flat, keys):
            targets = sorted((target for target in settings['comparison_targets'] if target['key'] == key),
                             key=lambda target: target['n'])
            points = sorted((winner for winner in winners
                             if winner['target']['key'] == key and winner['at_target']),
                            key=lambda winner: winner['target']['n'])
            if points:
                axis.plot([point['target']['n'] for point in points],
                          [point['ci_per_use'] for point in points], 'o-',
                          color='#0072b2', label='RBM (m=1, nh=12)')
                for point in points:
                    axis.annotate(f"{point['ci_per_use']:.8g}",
                                  (point['target']['n'], point['ci_per_use']),
                                  xytext=(0, 12), textcoords='offset points',
                                  ha='center', fontsize=8,
                                  bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
            reported = [target for target in targets if target['paper_ci_rate'] is not None]
            if reported:
                axis.plot([target['n'] for target in reported],
                          [target['paper_ci_rate'] for target in reported],
                          'x--', color='#777', label='Paper')
            axis.set(title=f"{key}, fixed p/gamma={targets[0]['cap']:.10g}",
                     xlabel='Channel uses n', ylabel='CI / n (bits per use)',
                     xticks=[target['n'] for target in targets])
            axis.margins(x=.2, y=.4)
            axis.grid(alpha=.2)
            if axis.lines:
                axis.legend()
            else:
                axis.text(.5, .5, 'Awaiting fixed-p results', transform=axis.transAxes,
                          ha='center', color='#666')
        for axis in list(axes.flat)[len(keys):]:
            axis.set_visible(False)
        fig.suptitle(f'{channel}: best observed CI at the paper parameter', fontweight='bold')
        temporary = HERE / f'{channel}_CI_vs_n.tmp.png'
        fig.savefig(temporary, dpi=140, metadata={'Software': None})
        plt.close(fig)
        temporary.replace(HERE / f'{channel}_CI_vs_n.png')


def write_gallery(results, winners):
    """Write the convergence gallery, starring the best fixed-target seeds."""
    by = {(winner['family'], winner['target']['key'], winner['target']['n']): winner
          for winner in winners}
    gallery = []
    for result in results:
        key = (result['family'], result['case'], result['n'])
        winner = by.get(key)
        star = winner is not None and winner['seed'] == result['seed'] and winner['at_target']
        label = (f"{'★ ' if star else ''}{result['family']}: {result['case']}, n={result['n']}, "
                 f"seed={result['seed']}; p_max={result['target_p']:.10g}; "
                 +('target not reached' if result['ci_per_use'] is None else
                   f"CI={result['ci_at_target']:.10g}, CI/n={result['ci_per_use']:.10g}"))
        target = winner['target']
        directory = Path(target['data_root']) / result['family'] / result['case'] / f"n{result['n']}"
        relative = os.path.relpath(directory / f"seed{result['seed']}", HERE)
        gallery.append(f'<details class="{"winner" if star else ""}"><summary>{html.escape(label)}</summary>'
                       f'<a href="{relative}/training.log">CI log</a>'
                       f'<img loading="lazy" src="{relative}/convergence.png"></details>')
    atomic_text(HERE / 'plots.html', '<!doctype html><meta charset="utf-8">'+STYLE
        +'<a href="progress.html">Dashboard</a><h1>Completed CI runs</h1>'+''.join(gallery))


def render(settings, state, runtime, redraw=False):
    """Refresh the dashboard, numeric comparison table and starred run gallery."""
    results, winners, failures = collect(settings)
    with LOCK:
        active = list(ACTIVE.values())
        cell_errors = list(CELL_ERRORS)
    failures.extend(cell for cell in cell_errors
                    if not any(failure.startswith(cell+'/seed') for failure in failures))
    summary, points, _ = write_comparison(settings, winners, results, active)
    new_completed = len(results) - settings['prior_completed_attempts']
    status = dict(state=state, completed_attempts=len(results), scheduled_attempts=settings['combined_total_attempts'],
                  new_completed_attempts=new_completed, new_scheduled_attempts=settings['total_attempts'],
                  targets_reached=sum(row['target_reached'] for row in results),
                  target_not_reached=sum(not row['target_reached'] for row in results),
                  active=active, errors=failures, comparison_rows=points,
                  snapshot_utc=points[0]['snapshot_utc'])
    runtime.atomic_json(HERE / 'progress.json', status)
    runtime.atomic_json(HERE / 'results.json', results)
    if redraw:
        charts(settings, winners, runtime.plt)

    cards = []
    for cell in active:
        target = settings['targets'][cell['target_index']]
        directory = HERE / cell['family'] / target['key'] / f"n{target['n']}"
        for seed in settings['seeds']:
            path = directory / f'seed{seed}/progress.json'
            if not path.exists():
                continue
            live = json.loads(path.read_text())
            if live['state'] != 'running':
                continue
            relative = f"{cell['family']}/{target['key']}/n{target['n']}/seed{seed}"
            cards.append(f'<article><h3>RBM: {target["key"]}, n={target["n"]}</h3>'
                         f'<p>Seed {seed}; {live["stage"]}, update {live["epoch"]}; '
                         f'p/gamma={live["p"]:.11g}; best CI={live["best_ci"]:.9g} bits</p>'
                         f'<a href="{relative}/progress.html">Live plot and CI log</a></article>')
    header = (f'<h1>RBM-only p_max CI optimization</h1>'
              f'<p><b>{state}: {new_completed}/{settings["total_attempts"]} remaining attempts complete.</b> '
              f'Combined record: {len(results)}/{settings["combined_total_attempts"]} terminal attempts; '
              f'{status["targets_reached"]} at paper p, {status["target_not_reached"]} below it; '
              f'{len(failures)} numerical failures.</p>'
              '<p>Fresh populations; up to 2,000 Bee continuation updates, then 2,000 full Bee updates at fixed p, '
              'followed by 1,000 fixed-p Adam updates. No warmup. Two workers, one numerical thread each.</p>'
              '<p><a href="CI_live_log.csv">Append-only live CI log</a> | '
              '<a href="CI_comparison.csv">All 29 paper points</a> | '
              '<a href="CI_runs.csv">All 87 seed statuses</a> | '
              '<a href="plots.html">Convergence plots ★</a> | <a href="CI_run.ipynb">Notebook</a> | '
              '<a href="settings.json">Configuration</a></p>')
    images = ''.join(f'<h2>{channel} CI/n versus n</h2><img src="{channel}_CI_vs_n.png?v={len(results)}">'
                     for channel in ('Depol', 'Dephrasure', 'GAD')
                     if (HERE / f'{channel}_CI_vs_n.png').exists())
    atomic_text(HERE / 'progress.html', '<!doctype html><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="5">'+STYLE+header+summary
        +'<h2>Active attempts</h2><div class="active">'+''.join(cards)+'</div>'+images)
    write_gallery(results, winners)
    return status


def run_cell(settings, family, target_index):
    """Run a setting/n's seeds sequentially through the existing worker entry point."""
    target = settings['targets'][target_index]
    key = (family, target_index)
    with LOCK:
        ACTIVE[key] = dict(family=family, target_index=target_index,
                           case=target['key'], n=target['n'])
    directory = HERE / family / target['key'] / f"n{target['n']}"
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(PATH='/usr/bin:/bin', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                       MPLBACKEND='Agg', THRESHOLD_PLOT_CACHE=str(HERE / '.plot_cache' / f'{family}_{target_index}'))
    try:
        with (directory / 'worker.log').open('a') as log:
            process = subprocess.run([sys.executable, str(HERE / 'ci_worker.py'), '--family', family,
                                      '--target', str(target_index)], cwd=HERE, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
            if process.returncode:
                with LOCK:
                    CELL_ERRORS.append(f"{family}/{target['key']}/n{target['n']}")
    finally:
        with LOCK:
            ACTIVE.pop(key)


def record_notebook():
    """Embed final summaries into the existing display cell without changing its code."""
    path = HERE / 'CI_run.ipynb'
    book = json.loads(path.read_text())
    cell = next(cell for cell in book['cells'] if cell['id'] == 'recorded-results')
    cell['outputs'] = [dict(output_type='display_data', metadata={},
                            data={'text/html': (HERE / 'summary.html').read_text()})]
    for channel in ('Depol', 'GAD', 'Dephrasure'):
        path = HERE / f'{channel}_CI_vs_n.png'
        if path.exists():
            cell['outputs'].append(dict(output_type='display_data', metadata={},
                data={'image/png': base64.b64encode(path.read_bytes()).decode()}))
    (HERE / 'CI_run.ipynb').write_text(json.dumps(book, indent=1)+'\n')


def main():
    """Validate sources, resume incomplete cells and publish progress until all finish."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-only', action='store_true')
    options = parser.parse_args()
    import study_functions as runtime
    settings = json.loads((HERE / 'settings.json').read_text())
    fingerprint = runtime.verify_sources()
    if settings['families'] != ['current_RBM']:
        raise RuntimeError('This continuation only runs current_RBM.')
    for record in json.loads((HERE / 'prior_results.json').read_text()):
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('A preserved RBM result changed; do not overwrite it.')
    results, _, _ = collect(settings)
    if any(row['fingerprint'] not in (fingerprint, settings['prior_fingerprint']) for row in results):
        raise RuntimeError('Saved results belong to different study inputs.')
    if options.render_only:
        render(settings, 'inspection', runtime, redraw=True)
        return
    cells = [(family, index) for index, target in sorted(enumerate(settings['targets']),
              key=lambda item: (item[1]['n'], item[1]['channel'], item[1]['key']))
             for family in settings['families']
             if not all((HERE / family / target['key'] / f"n{target['n']}/seed{seed}/result.json").exists()
                        for seed in settings['seeds'])]
    render(settings, 'running', runtime, redraw=True)
    count = len(results)
    last_chart = time.monotonic()
    with ThreadPoolExecutor(max_workers=settings['workers']) as pool:
        pending = {pool.submit(run_cell, settings, family, index) for family, index in cells}
        while pending:
            done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            current = len(collect(settings)[0])
            redraw = current != count or time.monotonic() - last_chart >= settings['live_plot_seconds']
            render(settings, 'running', runtime, redraw=redraw)
            if redraw:
                last_chart = time.monotonic()
            count = current
    _, _, failures = collect(settings)
    state = 'finished_with_failures' if failures or CELL_ERRORS else 'finished'
    status = render(settings, state, runtime, redraw=True)
    record_notebook()
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    with (HERE / '.batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
