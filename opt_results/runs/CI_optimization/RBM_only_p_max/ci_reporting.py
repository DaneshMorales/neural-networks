"""Present all RBM p_max points in one consistent table per channel.

Rows use repository p for both measurements and converted paper targets. CI is
block coherent information in bits; CI/n is bits per channel use. Scalar seed
records, point checkpoints and explicitly unstarted rows share the same schema.
Only CI/n at the exact target p can satisfy a reported numerical benchmark.
"""

import csv
from datetime import datetime, timezone
import html
import io
import json
import math
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
FIELDS = ['channel', 'N', 'q', 'n', 'run_status', 'paper_p', 'p_status',
          'our_p', 'our_CI', 'our_CI/n', 'paper_CI/n', 'result', 'seed',
          'stage', 'update', 'completed_seeds', 'at_p_seeds',
          'source_fingerprint', 'source_file', 'snapshot_utc']
LAST_LOGGED = {}


def describe(target, record, seed, status, source):
    """Build one report row from a saved result, live progress or best metadata.

    Args:
        target: Setting dictionary containing channel, fixed N/q, n and cap.
            paper_ci_rate is positive when reported, otherwise None.
        record: Scalar JSON dictionary, or None before an attempt starts.
        seed: Configured integer seed, or None for an unstarted point.
        status: Human-readable execution status; separate from CI achievement.
        source: Path to the record, or None for an unstarted row.

    Returns:
        Dictionary using FIELDS. Missing measurements remain None. The result
        uses half the last printed unit at five significant figures, and only
        compares CI/n when the measured p exactly equals the paper target.
    """
    record = {} if record is None else record
    p = record.get('final_p', record.get('p'))
    ci = record.get('final_ci', record.get('best_ci', record.get('ci')))
    rate = None if ci is None else ci / target['n']
    paper = target['paper_ci_rate']
    if p is None:
        p_status = 'not run' if status == 'not run' else 'not evaluated'
    else:
        p_status = 'reached' if p == target['cap'] else 'below'
    if p is None:
        result = 'Not run' if status == 'not run' else 'No measurement yet'
    elif p != target['cap']:
        result = 'No: below paper p'
    elif paper is None:
        result = 'Paper CI/n unreported'
    elif rate is None:
        result = 'No CI measurement yet'
    else:
        tolerance = 0.5 * 10 ** (math.floor(math.log10(paper)) - 4)
        difference = rate - paper
        percent = 100 * difference / paper
        if abs(difference) <= tolerance:
            result = 'Yes: reported precision'
        elif difference > 0:
            result = f'Yes: {percent:+.6g}% above'
        else:
            result = f'No: {percent:.6g}% below'
    return dict(channel=target['channel'], N=target['fixed'].get('N'),
                q=target['fixed'].get('q'), n=target['n'], run_status=status,
                paper_p=target['cap'], p_status=p_status, our_p=p, our_CI=ci,
                **{'our_CI/n': rate, 'paper_CI/n': paper}, result=result,
                seed=seed, stage=record.get('stage', record.get('phase', '')),
                update=record.get('epoch'), completed_seeds=None, at_p_seeds=None,
                source_fingerprint=record.get('fingerprint', ''),
                source_file='' if source is None else str(source))


def comparison_rows(settings, winners, results, active):
    """Read current scalar progress and return all 29 point rows and 87 seed rows.

    settings contains comparison_targets with data_root paths and three seeds.
    Completed prior records keep their original fingerprint and source path.
    A point shows the retained checkpoint ranked by p, then CI at that p.
    Its execution status summarizes every seed, including pending and failed
    attempts; expanding the channel table exposes each seed's own measurement.
    """
    saved = {(row['case'], row['n'], row['seed']): row for row in results}
    best = {(row['target']['key'], row['target']['n']): row for row in winners}
    active_points = {(cell['case'], cell['n']) for cell in active}
    points, seeds = [], []
    for target in sorted(settings['comparison_targets'], key=lambda item: (
            item['channel'], item['key'], item['n'])):
        directory = Path(target['data_root']) / 'current_RBM' / target['key'] / f"n{target['n']}"
        rows = []
        for seed in settings['seeds']:
            attempt = directory / f'seed{seed}'
            record = saved.get((target['key'], target['n'], seed))
            if record is not None:
                status = 'completed' if record['target_reached'] else 'completed below target'
                source = attempt / 'result.json'
            elif (attempt / 'progress.json').exists():
                source = attempt / 'progress.json'
                record = json.loads(source.read_text())
                status = 'failed' if record['state'] == 'failed' else 'running'
            elif (attempt / 'error.json').exists():
                source, record, status = attempt / 'error.json', None, 'failed'
            else:
                source, record, status = None, None, 'not run'
            row = describe(target, record, seed, status, source)
            rows.append(row)
            seeds.append(row)

        completed = sum(row['run_status'].startswith('completed') for row in rows)
        reached = sum(row['p_status'] == 'reached' for row in rows)
        failed = sum(row['run_status'] == 'failed' for row in rows)
        live = next((row for row in rows if row['run_status'] == 'running'), None)
        if live is not None:
            status = (f"running: seed {live['seed']}, {live['stage']} {live['update']}; "
                      f'{completed}/3 completed, {reached}/3 at p')
        elif (target['key'], target['n']) in active_points:
            status = f'running: initializing; {completed}/3 completed'
        elif failed:
            status = f'{failed}/3 failed; {completed}/3 completed'
        elif completed == len(rows):
            status = f'completed {completed}/3; {reached}/3 at p'
        elif completed:
            status = f'queued; {completed}/3 completed'
        else:
            status = 'not run'
        winner = best.get((target['key'], target['n']))
        if winner is not None:
            point = describe(target, winner, winner['seed'], status, directory / 'best.json')
        else:
            point = describe(target, None, None, status, None)
        point.update(completed_seeds=completed, at_p_seeds=reached)
        points.append(point)
    return points, seeds


def table(rows, channel, per_seed=False):
    """Render the requested columns in the same order for any channel's rows.

    rows are comparison_rows dictionaries. per_seed adds the seed column;
    otherwise a starred seed in the status links to the retained checkpoint.
    Paper and measured p always share the repository convention, including
    Depol. Missing paper CI values are explicitly labelled unreported.
    """
    columns = [('N', 'N')] if channel == 'GAD' else [('q', 'q')] if channel == 'Dephrasure' else []
    columns += [('n', 'n')]
    if per_seed:
        columns += [('seed', 'seed')]
    columns += [('run_status', 'run status'), ('paper_p', 'paper p'),
                ('p_status', 'p_status'), ('our_p', 'our p'), ('our_CI', 'our CI'),
                ('our_CI/n', 'our CI/n'), ('paper_CI/n', 'paper CI/n'), ('result', 'result')]
    headers = ''.join(f'<th>{label}</th>' for _, label in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row[key]
            if value is None:
                value = 'unreported' if key == 'paper_CI/n' else '—'
            elif isinstance(value, float):
                value = f'{value:.12g}' if key in ('our_p', 'paper_p') else f'{value:.10g}'
            value = html.escape(str(value))
            if key == 'run_status' and row['source_file']:
                source = Path(row['source_file'])
                if per_seed:
                    log = source.parent / 'training.log'
                    value += f'<br><a href="{html.escape(os.path.relpath(log, HERE))}">CI log</a>'
                else:
                    checkpoint = source.with_name('best.pt')
                    value += (f'<br><a href="{html.escape(os.path.relpath(checkpoint, HERE))}">'
                              f'★ seed {row["seed"]}</a>')
            numeric = key not in ('run_status', 'p_status', 'result')
            cells.append(f'<td class="{"number" if numeric else "text"}">{value}</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    return '<div class="scroll"><table><thead><tr>' + headers + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table></div>'


def atomic_text(path, content):
    """Replace one UTF-8 report at Path path without exposing partial contents."""
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(content)
    temporary.replace(path)


def write_comparison(settings, winners, results, active):
    """Refresh channel tables, CSV snapshots and an append-only scalar live log.

    Return the HTML and both row lists for the coordinator's progress JSON.
    The live log starts with every seed, including unstarted rows, then appends
    only changed scalar records. Tables always include every paper point.
    """
    points, seeds = comparison_rows(settings, winners, results, active)
    snapshot = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    for row in points + seeds:
        row['snapshot_utc'] = snapshot
    for rows, filename, export in (
            (points, 'CI_comparison.csv', 'CI_RBM_p_max_comparison.csv'),
            (seeds, 'CI_runs.csv', 'CI_RBM_p_max_runs.csv')):
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(HERE / filename, stream.getvalue())
        atomic_text(Path(settings['workspace_csv']) / export, stream.getvalue())

    log_path = HERE / 'CI_live_log.csv'
    initial = not log_path.exists()
    with log_path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if initial:
            writer.writeheader()
        for row in seeds:
            key = (row['channel'], row['N'], row['q'], row['n'], row['seed'])
            values = tuple(row[name] for name in FIELDS if name != 'snapshot_utc')
            if LAST_LOGGED.get(key) != values:
                writer.writerow(row)
                LAST_LOGGED[key] = values

    sections = []
    for channel in ('Depol', 'Dephrasure', 'GAD'):
        selected = [row for row in points if row['channel'] == channel]
        details = [row for row in seeds if row['channel'] == channel]
        sections.append(f'<h2>{channel}</h2>' + table(selected, channel)
                        + '<details><summary>All three seeds: same columns and individual CI logs</summary>'
                        + table(details, channel, per_seed=True) + '</details>')
    summary = ('<p><b>Every p uses the repository convention, including converted paper targets.</b> '
               'For GAD, p denotes gamma. CI is block CI in bits; CI/n is bits per channel use. '
               'The result column tests the paper CI/n at the same p. A completed budget does not mean '
               'the benchmark CI was achieved. Yes: reported precision means agreement within half '
               'the last printed unit at five significant figures. Running measurements are provisional. '
               'Each point shows its retained best checkpoint; every seed is available below it.</p>'
               f'<p>UTC snapshot: {snapshot}</p>' + ''.join(sections))
    atomic_text(HERE / 'summary.html', summary)
    return summary, points, seeds
