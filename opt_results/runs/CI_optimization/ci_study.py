"""Schedule CI attempts and render the existing scalar/plot record format."""

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import fcntl
import html
import io
import json
from pathlib import Path
import subprocess
import sys
import threading


HERE = Path(__file__).resolve().parent
ACTIVE = {}
CELL_ERRORS = []
LOCK = threading.Lock()
STYLE = ('<style>body{font:16px system-ui;max-width:1500px;margin:2em auto;padding:0 1em;'
         'color:#172a3c}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}'
         'th,td{padding:.4em;border-bottom:1px solid #dbe2e8;text-align:left}img{max-width:100%}'
         'summary{cursor:pointer;margin:.7em 0}.winner{border-left:4px solid #bd8b00;padding-left:1em}'
         '.active{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:1em}'
         'article{border:1px solid #dbe2e8;padding:1em;border-radius:8px}.scroll{overflow:auto}</style>')


def collect(settings):
    """Read completed scalar results, winning metadata and task-local errors."""
    results, winners, failures = [], [], []
    for family in settings['families']:
        for target in settings['targets']:
            directory = HERE / family / target['key'] / f"n{target['n']}"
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
    for channel in sorted({target['channel'] for target in settings['targets']}):
        keys = sorted({target['key'] for target in settings['targets']
                       if target['channel'] == channel})
        columns = min(2, len(keys))
        rows = (len(keys)+columns-1)//columns
        fig, axes = plt.subplots(rows, columns, figsize=(7*columns, 4.8*rows),
                                 squeeze=False, constrained_layout=True)
        for axis, key in zip(axes.flat, keys):
            targets = sorted((target for target in settings['targets'] if target['key'] == key),
                             key=lambda target: target['n'])
            for family, color, shift in (('current_RBM', '#0072b2', 12),
                                          ('paper_FF', '#d55e00', -24)):
                points = sorted((winner for winner in winners if winner['family'] == family
                                 and winner['target']['key'] == key and winner['at_target']),
                                key=lambda winner: winner['target']['n'])
                if points:
                    axis.plot([point['target']['n'] for point in points],
                              [point['ci_per_use'] for point in points], 'o-',
                              color=color, label=family)
                    for point in points:
                        axis.annotate(f"{point['ci_per_use']:.8g}",
                                      (point['target']['n'], point['ci_per_use']),
                                      xytext=(0, shift), textcoords='offset points',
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


def write_comparison(settings, winners, completed):
    """Write the fixed-target CSV and HTML comparison; return its HTML."""
    csv_stream = io.StringIO(newline='')
    fields = ['family', 'channel', 'N', 'q', 'n', 'target_p', 'target_reached',
              'ci', 'ci_per_use', 'paper_ci_per_use', 'difference', 'seed']
    writer = csv.DictWriter(csv_stream, fieldnames=fields)
    writer.writeheader()
    table = []
    for winner in winners:
        target = winner['target']
        rate = winner['ci_per_use'] if winner['at_target'] else None
        paper = target['paper_ci_rate']
        row = dict(family=winner['family'], channel=target['channel'], **target['fixed'],
                   n=target['n'], target_p=target['cap'], target_reached=winner['at_target'],
                   ci=winner['ci'] if winner['at_target'] else None, ci_per_use=rate,
                   paper_ci_per_use=paper, difference=rate-paper if rate is not None and paper is not None else None,
                   seed=winner['seed'])
        writer.writerow(row)
        values = [row['family'], target['key'], row['n'], f"{row['target_p']:.10g}",
                  'not reached' if rate is None else f"{row['ci']:.10g}",
                  '—' if rate is None else f'{rate:.10g}', 'unreported' if paper is None else f'{paper:.10g}']
        checkpoint = f"{winner['family']}/{target['key']}/n{target['n']}/best.pt"
        table.append('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in values)
                     +f'<td><a href="{checkpoint}">★ seed {winner["seed"]}</a></td></tr>')
    (HERE / 'CI_comparison.csv').write_text(csv_stream.getvalue())
    images = ''.join(f'<h2>{channel}</h2><img src="{channel}_CI_vs_n.png?v={completed}">'
                     for channel in sorted({target['channel'] for target in settings['targets']})
                     if (HERE / f'{channel}_CI_vs_n.png').exists())
    summary = ('<p>CI/n is an achievable capacity lower bound. Comparisons use the exact fixed paper parameter. '
               '★ identifies the saved best model; its checkpoint includes parameters and normalized nn_state.</p>'
               + images + '<div class="scroll"><table><tr><th>Family</th><th>Channel</th><th>n</th>'
               '<th>Target p/gamma</th><th>CI (bits)</th><th>CI/n</th><th>Paper CI/n</th><th>Model</th></tr>'
               + ''.join(table) + '</table></div>')
    (HERE / 'summary.html').write_text(summary)

    return summary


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
        relative = f"{result['family']}/{result['case']}/n{result['n']}/seed{result['seed']}"
        gallery.append(f'<details class="{"winner" if star else ""}"><summary>{html.escape(label)}</summary>'
                       f'<a href="{relative}/training.log">CI log</a>'
                       f'<img loading="lazy" src="{relative}/convergence.png"></details>')
    (HERE / 'plots.html').write_text('<!doctype html><meta charset="utf-8">'+STYLE
        +'<a href="progress.html">Dashboard</a><h1>Completed CI runs</h1>'+''.join(gallery))


def render(settings, state, runtime, redraw=False):
    """Refresh the dashboard, numeric comparison table and starred run gallery."""
    results, winners, failures = collect(settings)
    with LOCK:
        active = list(ACTIVE.values())
        cell_errors = list(CELL_ERRORS)
    failures.extend(cell for cell in cell_errors
                    if not any(failure.startswith(cell+'/seed') for failure in failures))
    status = dict(state=state, completed_attempts=len(results), scheduled_attempts=settings['total_attempts'],
                  targets_reached=sum(row['target_reached'] for row in results),
                  target_not_reached=sum(not row['target_reached'] for row in results),
                  active=active, errors=failures)
    runtime.atomic_json(HERE / 'progress.json', status)
    runtime.atomic_json(HERE / 'results.json', results)
    if redraw:
        charts(settings, winners, runtime.plt)

    summary = write_comparison(settings, winners, len(results))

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
            cards.append(f'<article><h2>{cell["family"]}: {target["key"]}, n={target["n"]}</h2>'
                         f'<p>Seed {seed}; {live["stage"]}, update {live["epoch"]}; '
                         f'p/gamma={live["p"]:.11g}; best CI={live["best_ci"]:.9g} bits</p>'
                         f'<a href="{relative}/progress.html">Live plot and CI log</a>'
                         f'<img src="{relative}/convergence.png?v={live["epoch"]}"></article>')
    header = (f'<h1>CI optimization</h1><p><b>{state}: {len(results)}/{settings["total_attempts"]}</b> attempts complete; '
              f'{status["targets_reached"]} reached the paper parameter; {len(failures)} failed.</p>'
              '<p>Fresh populations; up to 2,000 Bee continuation updates, then 2,000 full Bee updates at fixed p, '
              'followed by 1,000 fixed-p Adam updates. No warmup. Two workers, one numerical thread each.</p>'
              '<p><a href="plots.html">All completed run plots ★</a> | '
              '<a href="CI_comparison.csv">Numeric comparison</a> | <a href="CI_run.ipynb">Notebook</a> | '
              '<a href="settings.json">Configuration</a></p>')
    (HERE / 'progress.html').write_text('<!doctype html><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="15">'+STYLE+header+'<div class="active">'
        +''.join(cards)+'</div>'+summary)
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
    results, _, _ = collect(settings)
    if any(row['fingerprint'] != fingerprint for row in results):
        raise RuntimeError('Saved results belong to different study inputs.')
    if options.render_only:
        render(settings, 'inspection', runtime, redraw=True)
        return
    cells = [(family, index) for index, target in sorted(enumerate(settings['targets']),
              key=lambda item: (item[1]['n'], item[1]['channel'], item[1]['key']))
             for family in settings['families']
             if not all((HERE / family / target['key'] / f"n{target['n']}/seed{seed}/result.json").exists()
                        for seed in settings['seeds'])]
    count = -1
    with ThreadPoolExecutor(max_workers=settings['workers']) as pool:
        pending = {pool.submit(run_cell, settings, family, index) for family, index in cells}
        while pending:
            done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            current = len(collect(settings)[0])
            render(settings, 'running', runtime, redraw=current != count)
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
