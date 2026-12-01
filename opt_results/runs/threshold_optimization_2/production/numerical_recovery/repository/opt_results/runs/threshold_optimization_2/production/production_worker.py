"""Fixed-length Bee → Adam runs using the project's existing optimizer APIs."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import time

STUDY=Path(__file__).resolve().parent
REPO=STUDY.parents[3]

def context(study=STUDY):
    snapshot_bytes=(study/'input_snapshot.json').read_bytes()
    settings=json.loads(snapshot_bytes)
    os.chdir(REPO/'opt_results')
    os.environ['MPLBACKEND']='Agg'
    os.environ['THRESHOLD_PLOT_CACHE']=str(study/'.plot_cache'/os.environ.get('THRESHOLD_JOB_CACHE','summary'))
    ns={}
    exec(settings['imports'],ns)
    exec(settings['helpers'],ns)
    ns.update(STUDY_KIND='threshold',STUDY_ROOT=study,STUDY_LABEL='threshold_optimization_2/production',
        CASES=settings['cases'],N_RANGE=list(range(1,6)),SEEDS=settings['initial_seeds']+settings['extra_seeds'],
        PROBLEM=settings['problem'],BEE=settings['bee'],ADAM=settings['adam'],POLICY=settings['policy'],
        RULES=settings['rules'],CI_MARGIN=settings['ci_margin'],THREADS=1,SUMMARY_EVERY=5,
        LIVE_STATUS_SECONDS=5,LIVE_PLOT_SECONDS=30)
    exec(settings['exports'],ns)
    actual=ns['source_hashes']()
    for name,digest in actual.items():
        if settings['expected_sources'].get(name)!=digest:
            raise RuntimeError('Numerical source changed: '+name)
    actual.update(production_snapshot=hashlib.sha256(snapshot_bytes).hexdigest(),
                  production_worker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ns['source_hashes']=lambda:actual
    with (study/'.manifest.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fingerprint=ns['prepare_study']()
    return settings,ns,fingerprint

def write_live(ns,status):
    def value(x):
        return '—' if x is None else f'{x:.11g}' if isinstance(x,float) else str(x)
    columns=[('state','Status'),('case','Channel setting'),('n','Channel uses n'),('seed','Seed'),
        ('phase','Optimizer'),('epoch','Phase updates'),('p','Current p / gamma'),('current_ci','Active CI (bits)'),
        ('best_ci','Incumbent CI (bits)'),('threshold_p','Highest positive parameter this seed'),
        ('threshold_ci','CI at that parameter (bits)'),('elapsed_minutes','Minutes')]
    table=''.join(f'<tr><th>{label}</th><td>{ns["html"].escape(value(status.get(key)))}</td></tr>' for key,label in columns)
    page='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="15"><title>Threshold run — live CI</title><style>body{font:16px system-ui;max-width:1100px;margin:2em auto;padding:0 1em;color:#172a3c}td,th{padding:.4em .8em;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}pre{background:#f3f6f9;padding:1em;overflow:auto}</style>'
    page+='<p><a href="../../../progress.html">← Full threshold dashboard</a></p><h1>Live convergence and CI</h1><table>'+table+'</table>'
    image='convergence.png' if status.get('state')=='finished' else 'live_convergence.png'
    page+=f'<img src="{image}?v={ns["_live_revision"]}"><h2>Recent CI log</h2><pre>'+ns['html'].escape('\n'.join(ns['_live_lines']))+'</pre><p><a href="training.log">Compact log</a> · <a href="trace.csv.gz">Scalar history</a></p>'
    path=ns['LIVE_ROOT']/'progress.html'
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(page)
    os.replace(temporary,path)

def run(case_key,n,seed,study=STUDY):
    os.environ['THRESHOLD_JOB_CACHE']=f'{case_key}_n{n}_seed{seed}'
    settings,ns,fingerprint=context(study)
    case=next(c for c in settings['cases'] if c['key']==case_key)
    if n not in case['n_values'] or seed not in ns['SEEDS']:
        raise ValueError('Attempt outside the frozen configuration.')
    directory=study/case_key/f'n{n}'
    attempt=directory/f'seed{seed}'
    attempt.mkdir(parents=True,exist_ok=True)
    result_path=attempt/'result.json'
    if result_path.exists():
        saved=json.loads(result_path.read_text())
        if saved['fingerprint']!=fingerprint:
            raise RuntimeError('Completed result has different settings.')
        return saved
    torch=ns['torch']
    torch.manual_seed(seed)
    config=dict(settings['problem'],n=n,p=case['start'],channelType=case['channel'])
    for fixed in ['N','q']:
        if fixed in case:config[fixed]=case[fixed]
    model=ns['Model'](config)
    policy=ns['GradPolicy'](**settings['policy'],max_p=case['cap'],max_step=case['step'])
    optimizer=ns['generateOptimizer'](model,dict(settings['bee'],seed=seed),objective=ns['computeCI'],
        continuationPolicy=policy,graphingPolicy=None)
    winner=ns['load_best'](directory,fingerprint)
    best=None
    records=[]
    phases={}
    start=time.monotonic()
    ns.update(LIVE_ROOT=attempt,_live_job=dict(attempt=ns['SEEDS'].index(seed)+1,total_attempts=len(ns['SEEDS'])),_live_started=start)
    ns['write_progress_page']=lambda status:write_live(ns,status)
    try:
        for phase,maximum,offset in [('Bee',settings['rules']['bee_max_updates'],0),
                                    ('Adam',settings['rules']['adam_updates'],settings['rules']['bee_max_updates'])]:
            phase_start=time.monotonic()
            if phase=='Adam':
                # Existing API: the new backend starts from Bee's incumbent and p.
                optimizer=optimizer.updateOptimConfig(settings['adam'])
                optimizer.refreshObjective()
                best,winner=ns['consider'](best,winner,directory,optimizer.bestModel,ns['pack'](optimizer.bestModel),
                    float(optimizer.currentP),float(optimizer.bestValue),phase,0,seed,fingerprint)
            version_offset=0 if not records else max(r['objective_version'] for r in records)+1
            for _ in range(maximum):
                previous=ns['pack'](optimizer.bestModel) if phase=='Adam' else None
                begin=len(optimizer.continuationHistory)
                record=optimizer.step()
                p,ci=float(record['p']),float(record['best_objective'])
                flat=record['best_position'] if phase=='Bee' else ns['pack'](optimizer.model) if record['objective']==record['best_objective'] else previous
                best,winner=ns['consider'](best,winner,directory,optimizer.model,flat,p,ci,phase,optimizer.epoch,seed,fingerprint)
                if float(optimizer.currentP)!=p:
                    best,winner=ns['consider'](best,winner,directory,optimizer.bestModel,ns['pack'](optimizer.bestModel),
                        float(optimizer.currentP),float(optimizer.bestValue),phase,optimizer.epoch,seed,fingerprint)
                incoming=optimizer.continuationHistory[begin:]
                if optimizer.epoch in (1,maximum) or optimizer.epoch%5==0 or any(s.event=='p_step' for s in incoming):
                    for s in incoming:
                        records.append(dict(phase=phase,epoch=offset+s.epoch,local_epoch=s.epoch,
                            event='refresh' if s.event=='p_step' else s.event,objective_version=version_offset+s.objective_version,
                            p=s.p,best_objective=s.ci,dci_dp=s.dci_dp,
                            objective=float(record['objective']) if s.event=='update' else None,
                            population_mean=record.get('objective_mean') if s.event=='update' else None,
                            population_std=record.get('objective_std') if s.event=='update' else None))
                ns['prune_population_history'](optimizer)
                del record,flat,previous
                ns['publish_progress'](optimizer,case,n,seed,records,best,force=optimizer.epoch in (1,maximum))
            phases[phase]=dict(epochs=optimizer.epoch,stop_reason='fixed update count',
                elapsed_seconds=time.monotonic()-phase_start,final_p=float(optimizer.currentP),
                final_ci=float(optimizer.bestValue),CI_evaluations=getattr(optimizer,'totalEvaluations',None),
                p_gradient_evaluations=optimizer.pGradientEvaluations,p_step_count=len(optimizer.pHistory),
                effective_growth_window=policy.current_growth_threshold,mean_completed_window_wait=policy.average_wait,
                window_decay_count=len(policy.decayHistory))
            assert optimizer.epoch==maximum
            ns['save_trace'](attempt/'trace.csv.gz',records)
        if best is not None:
            probe=ns['Model'](best['problemConfig']);probe.setParams(best['flat_parameters'])
            with torch.no_grad():
                assert abs(float(ns['computeCI'](probe))-best['ci'])<1e-8
        result=dict(case=case,n=n,seed=seed,fingerprint=fingerprint,phases=phases,
            elapsed_seconds=time.monotonic()-start,threshold_p=None if best is None else best['p'],
            threshold_ci=None if best is None else best['ci'],warmup_epochs=0,
            handoff='existing updateOptimConfig: Bee incumbent at its current p; fresh Adam backend',
            interpretation='observed positive-CI lower bound; optimizer failure is not an upper bound')
        ns['save_trace'](attempt/'trace.csv.gz',records)
        ns['plot_run'](records,case,n,seed,attempt/'convergence.png')
        ns['atomic_json'](result_path,result)
        ns['_live_status'].update(state='finished',elapsed_minutes=result['elapsed_seconds']/60)
        ns['atomic_json'](attempt/'progress.json',ns['_live_status'])
        write_live(ns,ns['_live_status'])
        if (attempt/'live_convergence.png').exists():(attempt/'live_convergence.png').unlink()
        if (attempt/'error.json').exists():(attempt/'error.json').unlink()
        return result
    except BaseException as error:
        ns['save_trace'](attempt/'trace.csv.gz',records)
        ns['atomic_json'](attempt/'error.json',dict(error_type=type(error).__name__,message=str(error)[:600]))
        status=dict(ns.get('_live_status',{}),state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed')
        ns['atomic_json'](attempt/'progress.json',status)
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',required=True)
    parser.add_argument('--n',required=True,type=int)
    parser.add_argument('--seed',required=True,type=int)
    args=parser.parse_args()
    run(args.case,args.n,args.seed)
