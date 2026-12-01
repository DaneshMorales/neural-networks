"""Run a configured case with existing Bee, GradPolicy and scalar export helpers."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time

COHORT = Path(__file__).resolve().parent
REPO = COHORT.parents[3]

def save_diagnostics(path,rows):
    fields = ['epoch','p','incumbent_ci','active_best_ci','positive_sites','min_radius','max_radius',
              'max_stagnation','restarts_total','optimizer_ci_calls','elapsed_seconds']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    output = io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=output,mtime=0) as archive:
        archive.write(stream.getvalue().encode())
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes(output.getvalue())
    os.replace(temporary,path)

def execute(profile_name,seed,cohort=COHORT):
    snapshot_path = cohort/'input_snapshot.json'
    snapshot_bytes = snapshot_path.read_bytes()
    snapshot = json.loads(snapshot_bytes)
    if profile_name not in snapshot['profiles'] or seed not in snapshot['seeds']:
        raise ValueError('Unknown profile or seed.')
    profile = snapshot['profiles'][profile_name]
    study = cohort/profile_name
    os.chdir(REPO/'opt_results')
    os.environ['THRESHOLD_PLOT_CACHE'] = str(cohort/f'.plot_cache/{profile_name}_seed{seed}')
    os.environ['MPLBACKEND'] = 'Agg'
    ns = {}
    exec(snapshot['imports'],ns)
    exec(snapshot['helpers'],ns)
    ns.update(PROFILE_LABEL=profile['label'],STUDY_KIND='threshold',
        STUDY_ROOT=study,STUDY_LABEL=f'threshold_optimization_2/exploration_balance/{profile_name}',
        PROBLEM=snapshot['problem'],BEE=profile['bee'],POLICY=snapshot['policy'],
        CASES=[snapshot['case']],N_RANGE=[5],SEEDS=snapshot['seeds'],TOTAL_HOURS=1.,
        EPOCH_CAPS={'Bee':snapshot['epochs'],'Adam':0},BEE_TIME_FRACTION=1.,
        ADAM=dict(optimizerType='Adam',lr=.001,betas=(.9,.999),weight_decay=0.,amsgrad=True,backprop_through_updates=False),
        TIME_WEIGHTS={1:1,2:1,3:2,4:8,5:32},TRAINING_BUDGET_FRACTION=.9,
        CI_MARGIN=snapshot['ci_margin'],THREADS=1,SUMMARY_EVERY=5,LIVE_STATUS_SECONDS=5,LIVE_PLOT_SECONDS=30)
    exec(snapshot['objective'],ns)
    exec(snapshot['exports'],ns)
    hashes = ns['source_hashes']()
    for name,value in hashes.items():
        if snapshot['expected_sources'].get(name) != value:
            raise RuntimeError(f'Numerical source changed since the verified baseline: {name}')
    hashes.update(balance_snapshot=hashlib.sha256(snapshot_bytes).hexdigest(),
                  balance_worker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ns['source_hashes'] = lambda: hashes
    fingerprint = ns['prepare_study']()
    n = 5
    case = snapshot['case']
    directory = study/'Depol/n5'
    attempt = directory/f'seed{seed}'
    attempt.mkdir(parents=True,exist_ok=True)
    result_path = attempt/'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result['fingerprint'] != fingerprint:
            raise RuntimeError('Completed attempt belongs to different settings.')
        return result
    torch = ns['torch']
    torch.manual_seed(seed)
    model = ns['Model'](snapshot['problem'])
    policy = ns['GradPolicy'](**snapshot['policy'],max_p=case['cap'],max_step=case['step'])
    optimizer = ns['generateOptimizer'](model,dict(profile['bee'],seed=seed),
        objective=ns['computeCI'],continuationPolicy=policy,graphingPolicy=None)
    best = None
    winner = ns['load_best'](directory,fingerprint)
    records,diagnostics = [],[]
    epochs = snapshot['epochs']
    start = time.monotonic()
    ns['_live_started'] = start
    ns['_live_job'] = dict(attempt=snapshot['seeds'].index(seed)+1,total_attempts=len(snapshot['seeds']))
    first_target = None
    positive_updates = 0
    last_positive_epoch = None
    restarts = 0
    last_diag_export = 0.
    try:
        for _ in range(epochs):
            begin = len(optimizer.continuationHistory)
            record = optimizer.step()
            best,winner = ns['consider'](best,winner,directory,optimizer.model,record['best_position'],
                float(record['p']),float(record['best_objective']),'Bee',optimizer.epoch,seed,fingerprint)
            if float(optimizer.currentP) != float(record['p']):
                best,winner = ns['consider'](best,winner,directory,optimizer.bestModel,ns['pack'](optimizer.bestModel),
                    float(optimizer.currentP),float(optimizer.bestValue),'Bee',optimizer.epoch,seed,fingerprint)
            calls = optimizer.totalEvaluations+optimizer.pGradientEvaluations
            if first_target is None and best is not None and best['p']>=snapshot['target_p']:
                first_target = dict(epoch=optimizer.epoch,optimizer_ci_calls=calls,seconds=time.monotonic()-start)
            if optimizer.currentValue>snapshot['ci_margin']:
                positive_updates += 1
                last_positive_epoch = optimizer.epoch
            restarts += len(record['restarted_site_ids'])
            incoming = optimizer.continuationHistory[begin:]
            keep = optimizer.epoch in (1,epochs) or optimizer.epoch%5==0 or any(s.event=='p_step' for s in incoming)
            if keep:
                for s in incoming:
                    records.append(dict(phase='Bee',epoch=s.epoch,local_epoch=s.epoch,
                        event='refresh' if s.event=='p_step' else s.event,objective_version=s.objective_version,
                        p=s.p,best_objective=s.ci,dci_dp=s.dci_dp,
                        objective=float(record['objective']) if s.event=='update' else None,
                        population_mean=record.get('objective_mean') if s.event=='update' else None,
                        population_std=record.get('objective_std') if s.event=='update' else None))
                radii = optimizer.neighborhoodRadii
                diagnostics.append(dict(epoch=optimizer.epoch,p=float(optimizer.currentP),
                    incumbent_ci=float(optimizer.bestValue),active_best_ci=float(optimizer.currentValue),
                    positive_sites=int((optimizer.siteValues>snapshot['ci_margin']).sum()),
                    min_radius=float(radii.min()),max_radius=float(radii.max()),
                    max_stagnation=int(optimizer.stagnationCounts.max()),restarts_total=restarts,
                    optimizer_ci_calls=calls,elapsed_seconds=time.monotonic()-start))
            ns['prune_population_history'](optimizer)
            ns['publish_progress'](optimizer,case,n,seed,records,best,force=optimizer.epoch in (1,epochs))
            if time.monotonic()-last_diag_export>=5 or optimizer.epoch==epochs:
                save_diagnostics(attempt/'search_diagnostics.csv.gz',diagnostics)
                last_diag_export = time.monotonic()
        b = profile['bee']
        per_update = b['n_scouts']+b['n_elite_sites']*b['n_foragers_elite']+(b['n_sites']-b['n_elite_sites'])*b['n_foragers_site']
        assert optimizer.totalEvaluations==b['n_sites']+epochs*per_update+(b['n_sites']+1)*len(optimizer.pHistory)
        assert optimizer.pGradientEvaluations==epochs
        result = dict(profile=profile_name,profile_label=profile['label'],case=case,n=n,seed=seed,fingerprint=fingerprint,
            phases={'Bee':dict(epochs=epochs,stop_reason='fixed update count',final_p=float(optimizer.currentP),
                final_ci=float(optimizer.bestValue),CI_evaluations=optimizer.totalEvaluations,
                p_gradient_evaluations=optimizer.pGradientEvaluations,p_step_count=len(optimizer.pHistory),
                mean_completed_window_wait=policy.average_wait,effective_growth_window=policy.current_growth_threshold)},
            threshold_p=None if best is None else best['p'],threshold_ci=None if best is None else best['ci'],
            elapsed_seconds=time.monotonic()-start,candidates_per_update=per_update,optimizer_ci_calls=calls,
            first_target_epoch=None if first_target is None else first_target['epoch'],
            optimizer_ci_calls_to_target=None if first_target is None else first_target['optimizer_ci_calls'],
            seconds_to_target=None if first_target is None else first_target['seconds'],
            target_p=snapshot['target_p'],positive_active_fraction=positive_updates/epochs,
            last_positive_active_epoch=last_positive_epoch,restarts_total=restarts,
            final_positive_sites=diagnostics[-1]['positive_sites'],pre_training_refresh=False,warmup_epochs=0)
        if best is not None:
            probe = ns['Model'](best['problemConfig'])
            probe.setParams(best['flat_parameters'])
            with torch.no_grad():
                assert abs(float(ns['computeCI'](probe))-best['ci'])<1e-8
        ns['save_trace'](attempt/'trace.csv.gz',records)
        save_diagnostics(attempt/'search_diagnostics.csv.gz',diagnostics)
        ns['plot_run'](records,case,n,seed,attempt/'convergence.png')
        ns['atomic_json'](result_path,result)
        ns['_live_status'].update(state='finished',elapsed_minutes=(time.monotonic()-start)/60)
        ns['atomic_json'](study/'progress.json',ns['_live_status'])
        ns['write_progress_page'](ns['_live_status'])
        return result
    except BaseException as error:
        ns['save_trace'](attempt/'trace.csv.gz',records)
        if diagnostics: save_diagnostics(attempt/'search_diagnostics.csv.gz',diagnostics)
        ns['atomic_json'](attempt/'error.json',dict(error_type=type(error).__name__,message=str(error)[:600]))
        status = dict(ns.get('_live_status',{}),state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                      seed=seed,profile=profile_name,error_type=type(error).__name__)
        ns['atomic_json'](study/'progress.json',status)
        raise

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',required=True)
    parser.add_argument('--seed',required=True,type=int)
    args = parser.parse_args()
    execute(args.profile,args.seed)
