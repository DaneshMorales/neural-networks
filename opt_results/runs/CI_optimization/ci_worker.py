"""Run fresh Bee continuation, fixed-p Bee search, then fixed-p Adam refinement.

One process handles the three seeds for one family and setting/n. This keeps a
single best checkpoint without competing writers. All numerical optimization
uses the repository's existing APIs; only scalar history is retained here.

Internal job dictionaries group the target record from settings.json, family,
seed, source fingerprint, attempt Path, monotonic start time, and settings.
"""

import argparse
from copy import deepcopy
import gc
import html
import json
import math
import os
from pathlib import Path
import time
import traceback

from study_functions import (
    Model, GradPolicy, atomic_json, computeCI, draw_ci_vs_p, draw_p_vs_epoch,
    generateOptimizer, pack, plt, prune_population_history, save_trace, torch,
    verify_sources,
)


HERE = Path(__file__).resolve().parent


def save_best(optimizer, job):
    """Save one independently verified model, ordered by reached p then CI.

    Below the cap this is a continuation checkpoint. At the cap p is fixed,
    so comparisons select the highest CI. Parameters and normalized amplitudes
    are stored together; no population or optimizer state is serialized.

    Args:
        optimizer: Existing Bee or Adam optimizer with evaluated bestModel.
        job: Attempt metadata dictionary described in the module docstring.
    """
    directory = job['attempt'].parent
    target = job['target']
    p, ci = float(optimizer.currentP), float(optimizer.bestValue)
    metadata = directory / 'best.json'
    if metadata.exists():
        previous = json.loads(metadata.read_text())
        if previous['fingerprint'] != job['fingerprint']:
            raise RuntimeError('Saved checkpoint belongs to different study inputs.')
        if (p, ci) <= (previous['p'], previous['ci']):
            return

    model = optimizer.getBestModel()
    parameters = pack(model)
    probe = Model(model.problemConfig)
    probe.setParams(parameters)
    with torch.no_grad():
        verified = float(computeCI(probe))
        state = probe.getState().detach().cpu()
    if not math.isfinite(verified) or abs(verified - ci) > 1e-10:
        raise RuntimeError('The checkpoint CI did not reproduce from its parameters.')

    record = dict(p=p, ci=verified, ci_per_use=verified/target['n'], seed=job['seed'],
                  at_target=p == target['cap'], fingerprint=job['fingerprint'],
                  phase=optimizer.optimConfig['optimizerType'], epoch=optimizer.epoch)
    temporary = directory / 'best.pt.tmp'
    torch.save(dict(record, problemConfig=deepcopy(model.problemConfig),
                    flat_parameters=parameters, nn_state=state), temporary)
    os.replace(temporary, directory / 'best.pt')
    atomic_json(metadata, record)


def plot_run(records, target, family, seed, path):
    """Plot the existing CI/p traces and readable fixed-p CI rates.

    Args:
        records: Scalar dictionaries in the save_trace format.
        target: A setting/n record from settings.json, including the cap and paper CI.
        family: 'current_RBM' or 'paper_FF'.
        seed: Integer identifying this fresh optimization attempt.
        path: Destination PNG Path; an existing image is replaced.
    """
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), constrained_layout=True)
    at_target = [row for row in records if row['p'] == target['cap']]
    best = max(at_target, key=lambda row: row['best_objective'], default=None)
    for phase, color in (('Bee', '#0072b2'), ('Adam', '#d55e00')):
        points = [row for row in records if row['phase'] == phase]
        axes[0].plot([row['epoch'] for row in points],
                     [row['best_objective'] for row in points], color=color, label=phase)
        points = [row for row in at_target if row['phase'] == phase]
        axes[1].plot([row['epoch'] for row in points],
                     [row['best_objective']/target['n'] for row in points], color=color)
    if target['paper_ci_rate'] is not None:
        axes[1].axhline(target['paper_ci_rate'], color='#777', linestyle='--',
                        label=f"Paper: {target['paper_ci_rate']:.8g}")
        axes[1].legend()
    if best is not None:
        axes[1].plot(best['epoch'], best['best_objective']/target['n'], '*',
                     color='#bd8b00', markersize=12)
    axes[0].set(ylabel='Best CI (bits)', title='Continuation and fixed-p optimization')
    axes[0].legend()
    axes[1].set(ylabel='CI / n (bits per use)', xlabel='Completed updates',
                title=f"CI at fixed p/gamma = {target['cap']:.10g}")
    draw_ci_vs_p(axes[2], records)
    draw_p_vs_epoch(axes[3], records)
    axes[2].set(xlabel='gamma' if target['channel'] == 'GAD' else 'p')
    axes[3].set(xlabel='Completed updates', ylabel=axes[2].get_xlabel())
    value = 'not reached' if best is None else (
        f"CI={best['best_objective']:.10g} bits; CI/n={best['best_objective']/target['n']:.10g}")
    fig.suptitle(f"{family}: {target['key']}, n={target['n']}, seed={seed}\n"
                 f"Target p/gamma={target['cap']:.10g}; {value}", fontweight='bold')
    for axis in axes:
        axis.grid(alpha=.2)
    fig.savefig(path, dpi=140, metadata={'Software': None})
    plt.close(fig)


def publish(optimizer, records, job, stage, state='running', draw=True):
    """Write scalar progress, compact logs and one plot for the active attempt.

    Args:
        optimizer: Evaluated Bee or Adam instance.
        records: Scalar dictionaries in the save_trace format.
        job: Attempt metadata dictionary described in the module docstring.
        stage: 'continuation', 'fixed_p_Bee', or 'Adam'.
        state: Progress label, such as 'running' or 'finished'.
        draw: Whether to replace the convergence PNG as well as scalar outputs.
    """
    attempt, target = job['attempt'], job['target']
    save_best(optimizer, job)
    status = dict(state=state, family=job['family'], case=target['key'],
                  n=target['n'], seed=job['seed'],
                  stage=stage, epoch=optimizer.epoch, p=float(optimizer.currentP),
                  target_p=target['cap'], current_ci=float(optimizer.currentValue),
                  best_ci=float(optimizer.bestValue),
                  elapsed_minutes=(time.monotonic()-job['started'])/60)
    save_trace(attempt / 'trace.csv.gz', records)
    atomic_json(attempt / 'progress.json', status)
    line = (f"{stage} epoch={status['epoch']} p={status['p']:.11g} "
            f"CI={status['current_ci']:.10g} bestCI={status['best_ci']:.10g}")
    with (attempt / 'training.log').open('a') as stream:
        stream.write(line + '\n')
    if draw:
        temporary = attempt / 'convergence.tmp.png'
        plot_run(records, target, job['family'], job['seed'], temporary)
        os.replace(temporary, attempt / 'convergence.png')
    rows = ''.join(f'<tr><th>{html.escape(key)}</th><td>{html.escape(str(value))}</td></tr>'
                   for key, value in status.items())
    page = ('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="15">'
            '<style>body{font:16px system-ui;max-width:1100px;margin:2em auto}'
            'th,td{padding:.3em;text-align:left}img{max-width:100%}</style>'
            '<a href="../../../../progress.html">Study dashboard</a><h1>CI optimization</h1>'
            f'<table>{rows}</table><img src="convergence.png?v={len(records)}">'
            '<p><a href="training.log">CI log</a> | <a href="trace.csv.gz">Scalar history</a></p>')
    (attempt / 'progress.html').write_text(page)


def train_phase(optimizer, updates, stage, offset, records, job):
    """Run a fixed update budget; continuation ends early only upon reaching its cap.

    The same Bee instance is used for continuation and its fixed-p stage. All
    recorded history fields are scalars; population histories are cleared after
    each update. `offset` places fresh Adam epochs after the completed Bee epochs.

    Args:
        optimizer: Existing evaluated Bee or Adam instance, mutated in place.
        updates: Positive integer update budget for this stage.
        stage: 'continuation', 'fixed_p_Bee', or 'Adam'.
        offset: Nonnegative completed-update count before this backend's epoch zero.
        records: Shared list to which scalar observations are appended.
        job: Attempt metadata dictionary described in the module docstring.

    Returns:
        Number of updates completed in this stage.
    """
    target, settings = job['target'], job['settings']
    last_status = last_plot = 0.
    completed = 0
    version_offset = 0
    if stage == 'Adam':
        version_offset = max(row['objective_version'] for row in records)+1
    for _ in range(updates):
        if stage == 'continuation' and float(optimizer.currentP) == target['cap']:
            break
        begin = len(optimizer.continuationHistory)
        record = optimizer.step()
        completed += 1
        incoming = optimizer.continuationHistory[begin:]
        changed = float(record['p']) != float(optimizer.currentP)
        if changed or completed == 1 or completed == updates or optimizer.epoch % settings['summary_every'] == 0:
            if incoming:
                for summary in incoming:
                    records.append(dict(phase=optimizer.optimConfig['optimizerType'],
                        epoch=offset+summary.epoch, local_epoch=summary.epoch,
                        event='refresh' if summary.event == 'p_step' else summary.event,
                        objective_version=version_offset+summary.objective_version, p=summary.p,
                        best_objective=summary.ci, dci_dp=summary.dci_dp,
                        objective=None, population_mean=None, population_std=None))
            else:
                records.append(dict(phase=optimizer.optimConfig['optimizerType'],
                    epoch=offset+optimizer.epoch, local_epoch=optimizer.epoch, event='update',
                    objective_version=version_offset+optimizer.objectiveVersion, p=float(optimizer.currentP),
                    best_objective=float(optimizer.bestValue), dci_dp=None,
                    objective=float(optimizer.currentValue), population_mean=None, population_std=None))
        prune_population_history(optimizer)
        del record
        now = time.monotonic()
        if now-last_status >= settings['live_status_seconds']:
            draw = now-last_plot >= settings['live_plot_seconds']
            publish(optimizer, records, job, stage, draw=draw)
            last_status = time.monotonic()
            if draw:
                last_plot = last_status
    publish(optimizer, records, job, stage)
    return completed


def run_attempt(target, family, seed, settings, fingerprint):
    """Run a fresh population, or return an already completed matching result.

    Args:
        target: A setting/n record from settings.json, with complete model configs.
        family: 'current_RBM' or 'paper_FF'.
        seed: Integer used for model initialization and the private Bee generator.
        settings: Study configuration, including all three update budgets.
        fingerprint: Source/configuration fingerprint returned by verify_sources.

    Returns:
        A compact result dictionary. Checkpoints, scalar traces and plots are
        written alongside it; target_not_reached results have null target CI.
    """
    attempt = HERE / family / target['key'] / f"n{target['n']}/seed{seed}"
    attempt.mkdir(parents=True, exist_ok=True)
    result_path = attempt / 'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result['fingerprint'] != fingerprint:
            raise RuntimeError('Saved attempt belongs to different study inputs.')
        return result
    torch.manual_seed(seed)
    started = time.monotonic()
    job = dict(target=target, family=family, seed=seed, fingerprint=fingerprint,
               attempt=attempt, started=started, settings=settings)
    policy = GradPolicy(**settings['policy'], max_p=target['cap'], max_step=target['step'])
    optimizer = generateOptimizer(Model(target['models'][family]), dict(settings['bee'], seed=seed),
                                  objective=computeCI, continuationPolicy=policy)
    optimizer.refreshObjective()
    records = []
    continuation = train_phase(optimizer, settings['continuation_updates'], 'continuation', 0,
                              records, job)
    reached = float(optimizer.currentP) == target['cap']
    fixed_updates = adam_updates = 0
    if reached:
        # Keep all Bee sites; only stop spending CI on increasing p.
        optimizer.continuationPolicy = None
        fixed_updates = train_phase(optimizer, settings['fixed_p_bee_updates'], 'fixed_p_Bee', 0,
                                   records, job)
        bee_epochs = optimizer.epoch
        optimizer = optimizer.updateOptimConfig(settings['adam'])
        optimizer.refreshObjective()
        adam_updates = train_phase(optimizer, settings['adam_updates'], 'Adam', bee_epochs,
                                  records, job)
    result = dict(fingerprint=fingerprint, family=family, case=target['key'],
                  channel=target['channel'], n=target['n'], seed=seed, target_p=target['cap'],
                  state='finished' if reached else 'target_not_reached', target_reached=reached,
                  ci_at_target=float(optimizer.bestValue) if reached else None,
                  ci_per_use=float(optimizer.bestValue)/target['n'] if reached else None,
                  final_p=float(optimizer.currentP), final_ci=float(optimizer.bestValue),
                  paper_ci_per_use=target['paper_ci_rate'], continuation_updates=continuation,
                  fixed_p_bee_updates=fixed_updates, adam_updates=adam_updates,
                  elapsed_seconds=time.monotonic()-started)
    publish(optimizer, records, job, 'Adam' if reached else 'continuation', state=result['state'])
    atomic_json(result_path, result)
    (attempt / 'error.json').unlink(missing_ok=True)
    return result


def main():
    """Run the configured seeds sequentially for one model family and setting/n."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=int, required=True)
    parser.add_argument('--family', choices=('current_RBM', 'paper_FF'), required=True)
    options = parser.parse_args()
    settings = json.loads((HERE / 'settings.json').read_text())
    fingerprint = verify_sources()
    torch.set_num_threads(settings['threads_per_worker'])
    torch.use_deterministic_algorithms(True)
    target = settings['targets'][options.target]
    failures = []
    for seed in settings['seeds']:
        try:
            run_attempt(target, options.family, seed, settings, fingerprint)
        except Exception as error:
            path = HERE / options.family / target['key'] / f"n{target['n']}/seed{seed}"
            path.mkdir(parents=True, exist_ok=True)
            failure = dict(error_type=type(error).__name__, message=str(error))
            atomic_json(path / 'error.json', failure)
            progress = path / 'progress.json'
            status = json.loads(progress.read_text()) if progress.exists() else {}
            atomic_json(progress, dict(status, state='failed', **failure))
            traceback.print_exc()
            failures.append(seed)
        finally:
            gc.collect()
    if failures:
        raise SystemExit(f'Failed seeds: {failures}')


if __name__ == '__main__':
    main()
