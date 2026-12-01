"""Schedule existing Bee runs; publish compact comparisons and live links."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
import fcntl
import hashlib
import html
import io
import json
import os
import statistics
import subprocess
import sys
import time

COHORT = Path(__file__).resolve().parent
REPO = COHORT.parents[3]
STATE = {'state':'preparing','phase':'preparing','jobs':{},'errors':[]}

def atomic(path,data):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n' if not isinstance(data,str) else data)
    os.replace(temporary,path)

def number(value,fmt='.10g'):
    return '—' if value is None else format(value,fmt)

def collect(snapshot):
    rows = []
    for name,profile in snapshot['profiles'].items():
        for seed in snapshot['seeds']:
            folder = COHORT/name/'Depol/n5'/f'seed{seed}'
            result = folder/'result.json'
            if result.exists():
                data = json.loads(result.read_text())
                data.update(state='complete',reused=False)
            else:
                data = dict(state=STATE['jobs'].get(f'{name}:{seed}','queued'),reused=False)
                status = COHORT/name/'progress.json'
                if status.exists():
                    live = json.loads(status.read_text())
                    if live.get('seed')==seed and data['state']=='running':
                        data.update(epoch=live.get('epoch'),current_p=live.get('p'),current_ci=live.get('current_ci'),
                                    threshold_p=live.get('threshold_p'),threshold_ci=live.get('threshold_ci'))
            data.update(profile=name,profile_label=profile['label'],seed=seed,
                        folder=os.path.relpath(folder,COHORT))
            rows.append(data)
    return rows

def publish(snapshot,plotter=None,redraw=False):
    rows = collect(snapshot)
    completed = [r for r in rows if r['state']=='complete']
    STATE['completed_attempts']=len(completed)
    STATE['scheduled_attempts']=len(rows)
    atomic(COHORT/'progress.json',STATE)
    atomic(COHORT/'results.json',rows)
    fields=['profile','seed','state','threshold_p','threshold_ci','elapsed_seconds','optimizer_ci_calls',
            'first_target_epoch','optimizer_ci_calls_to_target','seconds_to_target','positive_active_fraction',
            'last_positive_active_epoch','final_positive_sites','restarts_total','reused']
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    atomic(COHORT/'results.csv',stream.getvalue())
    winners={}
    for name in snapshot['profiles']:
        done=[r for r in completed if r['profile']==name and r.get('threshold_p') is not None]
        if done:
            winners[name]=max(done,key=lambda r:(r['threshold_p'],r['threshold_ci']))['seed']
    table=[]
    for row in rows:
        name,seed=row['profile'],row['seed']
        star=' ★' if row['state']=='complete' and winners.get(name)==seed else ''
        if row['state']=='complete':
            state='reused control' if row['reused'] else 'complete'
            link=f"{row['folder']}/convergence.png"
            details=f'<a href="{link}">convergence</a>'
        else:
            state=row['state']+(' '+str(row['epoch'])+'/1000' if row.get('epoch') is not None else '')
            details=f'<a href="{name}/progress.html">live CI / plots</a>'
        threshold=number(row.get('threshold_p'),'.11f')
        ci=number(row.get('threshold_ci'),'.7g')
        seconds=row.get('elapsed_seconds')
        target_calls=row.get('optimizer_ci_calls_to_target')
        active=row.get('positive_active_fraction')
        table.append(f'<tr><td>{html.escape(row["profile_label"])}</td><td>{seed}{star}</td>'
            f'<td>{state}</td><td>{threshold}</td><td>{ci}</td>'
            f'<td>{number(None if seconds is None else seconds/60,".2f")}</td>'
            f'<td>{number(target_calls,",d")}</td><td>{number(None if active is None else 100*active,".1f")}</td>'
            f'<td>{details}</td></tr>')
    summaries=[]
    for name,profile in snapshot['profiles'].items():
        done=[r for r in completed if r['profile']==name]
        positive=[r for r in done if r.get('threshold_p') is not None]
        success=[r for r in positive if r['threshold_p']>=snapshot['target_p']]
        median=statistics.median(r['threshold_p'] for r in positive) if positive else None
        best=max(positive,key=lambda r:(r['threshold_p'],r['threshold_ci']),default=None)
        model='—' if best is None else f'<a href="{best["folder"]}/../best.pt">best params + nn_state (seed {best["seed"]})</a>'
        summaries.append(f'<tr><td>{html.escape(profile["label"])}</td><td>{len(done)}/{len(snapshot["seeds"])}</td>'
            f'<td>{len(success)}/{len(done)} completed</td><td>{number(median,".11f")}</td><td>{model}</td></tr>')
    galleries=[]
    for name,profile in snapshot['profiles'].items():
        running=any(r['profile']==name and r['state']=='running' for r in rows)
        image=f'<img src="{name}/live_convergence.png?v={int(time.time())}">' if running else ''
        done=[r for r in completed if r['profile']==name]
        images=''.join(f'<details><summary>Seed {r["seed"]}'+(' ★' if winners.get(name)==r['seed'] else '')+
            f' — p={number(r.get("threshold_p"),".11f")}, CI={number(r.get("threshold_ci"),".7g")}</summary>'
            f'<img loading="lazy" src="{r["folder"]}/convergence.png"></details>' for r in done)
        galleries.append(f'<h3>{html.escape(profile["label"])}</h3><p><a href="{name}/progress.html">Live CI log and current run</a></p>{image}{images}')
    comparison='<img src="threshold_comparison.png?v='+str(len(completed))+'">' if (COHORT/'threshold_comparison.png').exists() else ''
    errors='' if not STATE['errors'] else '<p class="error">Failed attempts: '+html.escape(', '.join(STATE['errors']))+'. Completed attempts are preserved; rerun the notebook to retry incomplete attempts.</p>'
    page='''<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>Bee exploration balance — live comparison</title>
<style>body{font:16px system-ui;max-width:1450px;margin:2em auto;padding:0 1em;color:#172a3c}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:.5em;border-bottom:1px solid #d8e0e7;text-align:left}th{background:#f1f5f8}img{max-width:100%;height:auto}details{margin:1em 0}.error{color:#a22}.scroll{overflow:auto}</style>
<h1>Bee exploration balance — fresh seeds</h1><p><a href="../exploration_balance/progress.html">Previous seed comparison</a></p>'''+f'<p><b>{html.escape(STATE["state"])}</b> · {len(completed)}/{len(rows)} fresh attempts complete. Phase: {html.escape(STATE["phase"])}. Refreshes every 15 seconds.</p>'+errors+'''
<p>Depolarizing channel, n=5, m=1, raw RBM with 12 hidden nodes. Each attempt: 1,000 Bee updates; no Adam, no warmup. Original Playground continuation from p=0.063 to cap 0.065, target CI 10⁻⁶ bits. Two workers, one numerical thread each. Only scalar traces and one winning params + normalized nn_state checkpoint per profile are retained.</p>
<p>Two settings: 8 sites with 30 global scouts, local recruits 10/15 and stagnation limit 50 (115 candidates/update); or 8 sites with 40 global scouts, local recruits 6/8 and stagnation limit 100 (90 candidates/update). Seeds 104729, 130363, 155921, 181081, 206369 are new for both settings. Every attempt starts with a newly initialized model and Bee population; saved winners are used only for output ranking. ★ marks the highest threshold seed within each profile. All thresholds require CI &gt;10⁻⁷ bits.</p>
<p><a href="exploration_balance.ipynb">Reproducible notebook</a> · <a href="input_snapshot.json">Frozen input/source snapshot</a> · <a href="results.csv">Compact results CSV</a> · <a href="results.json">Results JSON</a></p>
<h2>Thresholds and search cost</h2>'''+comparison+'''
<div class="scroll"><table><tr><th>Profile</th><th>Seed</th><th>Status / updates</th><th>Highest p</th><th>CI there (bits)</th><th>Full minutes</th><th>CI calls to p≥0.06345</th><th>Active positive CI (%)</th><th>Plots / log</th></tr>'''+''.join(table)+'''</table></div>
<p>CI-call counts include gradient evaluations and continuation refreshes, excluding independent checkpoint verification. All ten fresh attempts use the same two-worker schedule. Evaluation counts are also recorded for direct cost comparisons. Final CI is measured at each run’s highest p; it is not the maximum CI earlier in continuation.</p>
<h2>Across seeds</h2><table><tr><th>Profile</th><th>Finished</th><th>Reached p≥0.06345</th><th>Median highest p</th><th>Winning saved state</th></tr>'''+''.join(summaries)+'''</table><p>Five fresh paired seeds per setting. Previous results are kept separately; together these give eight seeds per setting when complete. Queued or running attempts do not count as failures.</p>
<h2>Convergence and live CI logs</h2>'''+''.join(galleries)
    atomic(COHORT/'progress.html',page)
    if redraw and plotter is not None:
        draw(snapshot,rows,plotter)

def draw(snapshot,rows,plt):
    fig,axes=plt.subplots(1,2,figsize=(17,10),constrained_layout=True,gridspec_kw={'width_ratios':[2.6,1]})
    ax,cost=axes
    colors=['#34495e','#0072b2','#56a4c9','#d55e00','#df9a60']
    ylabels=[]
    ys=[]
    for i,(name,profile) in enumerate(snapshot['profiles'].items()):
        group=[r for r in rows if r['profile']==name]
        done=[r for r in group if r['state']=='complete' and r.get('threshold_p') is not None]
        winner=max(done,key=lambda r:(r['threshold_p'],r['threshold_ci']),default=None)
        for j,row in enumerate(group):
            y=-(i*(len(snapshot['seeds'])+1)+j)
            ys.append(y)
            ylabels.append(profile['label']+'; seed '+str(row['seed']))
            if row['state']=='complete' and row.get('threshold_p') is not None:
                star=winner is not None and row['seed']==winner['seed']
                ax.plot(row['threshold_p'],y,'*' if star else 'o',markersize=14 if star else 7,color=colors[i])
                label=f"p={row['threshold_p']:.11f}; CI={row['threshold_ci']:.6g}"
                if row.get('optimizer_ci_calls_to_target') is not None:
                    cost.barh(y,row['optimizer_ci_calls_to_target']/1000,height=.55,color=colors[i])
                    cost.text(row['optimizer_ci_calls_to_target']/1000+.2,y,f"{row['optimizer_ci_calls_to_target']:,}",va='center',fontsize=9)
                else:
                    cost.text(0,y,'target not reached',va='center',fontsize=9)
            else:
                label='no CI above margin' if row['state']=='complete' else row['state']
            ax.text(.06349,y,label,va='center',fontsize=9)
    ax.axvline(snapshot['target_p'],color='#555',linestyle='--',linewidth=1,label='Target p=0.06345')
    ax.set(yticks=ys,yticklabels=ylabels,xlabel='Highest p with CI > 10⁻⁷ bits',xlim=(.06299,.06417),ylim=(-(len(snapshot['profiles'])*(len(snapshot['seeds'])+1)),1),title='Achieved thresholds — ★ highest seed in each profile')
    ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    ax.set_xticks([.063,.06315,.0633,.06345])
    ax.grid(axis='x',alpha=.2)
    ax.legend(loc='lower left')
    cost.set(yticks=ys,yticklabels=[],ylim=(-(len(snapshot['profiles'])*(len(snapshot['seeds'])+1)),1),xlabel='CI evaluations (thousands)',title='Cost to first p ≥ 0.06345')
    successful=[r['optimizer_ci_calls_to_target']/1000 for r in rows if r.get('optimizer_ci_calls_to_target') is not None]
    cost.set_xlim(0,max(successful+[15])*1.3)
    cost.grid(axis='x',alpha=.2)
    fig.suptitle('Depolarizing n=5 · 1,000 Bee updates per seed\nFresh seeds · 30 scouts / stagnation 50 versus 40 scouts / stagnation 100',fontsize=14,fontweight='bold')
    temporary=COHORT/'threshold_comparison.tmp.png'
    fig.savefig(temporary,dpi=140,metadata={'Software':None})
    plt.close(fig)
    os.replace(temporary,COHORT/'threshold_comparison.png')

def run_one(name,seed):
    key=f'{name}:{seed}'
    STATE['jobs'][key]='running'
    attempt=COHORT/name/'Depol/n5'/f'seed{seed}'
    attempt.mkdir(parents=True,exist_ok=True)
    environment=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    with (attempt/'worker_errors.log').open('w') as errors:
        code=subprocess.call([sys.executable,str(COHORT/'balance_worker.py'),'--profile',name,'--seed',str(seed)],
                             stdout=subprocess.DEVNULL,stderr=errors,env=environment,cwd=REPO/'opt_results')
    STATE['jobs'][key]='complete' if code==0 else 'failed'
    if code:
        STATE['errors'].append(key)
    elif (attempt/'worker_errors.log').stat().st_size==0:
        (attempt/'worker_errors.log').unlink()
    return code

def run_group(name,seeds):
    return [run_one(name,seed) for seed in seeds]

def main():
    snapshot=json.loads((COHORT/'input_snapshot.json').read_text())
    os.chdir(REPO/'opt_results')
    os.environ['THRESHOLD_PLOT_CACHE']=str(COHORT/'.plot_cache/summary')
    os.environ['MPLBACKEND']='Agg'
    ns={}
    exec(snapshot['imports'],ns)
    ns['torch'].set_num_threads(1)
    plt=ns['plt']
    previous=(COHORT/snapshot['previous_cohort']/'.batch.lock').resolve()
    STATE['state']='queued'
    STATE['phase']='waiting for previous batch to finish'
    publish(snapshot,plt,redraw=True)
    publish(snapshot)
    with previous.open('r') as prior:
        fcntl.flock(prior,fcntl.LOCK_SH)
    stages=[('five fresh paired seeds',[(name,snapshot['seeds']) for name in snapshot['profiles']])]
    STATE['state']='running'
    count=-1
    with ThreadPoolExecutor(max_workers=snapshot['workers']) as pool:
        for phase,groups in stages:
            STATE['phase']=phase
            pending={pool.submit(run_group,name,seeds) for name,seeds in groups}
            while pending:
                done,pending=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                completed=sum(r['state']=='complete' for r in collect(snapshot))
                publish(snapshot,plt,redraw=completed!=count)
                count=completed
    STATE['state']='finished with failures' if STATE['errors'] else 'finished'
    STATE['phase']='complete'
    publish(snapshot,plt,redraw=True)
    publish(snapshot)
    print(json.dumps({k:STATE[k] for k in ('state','completed_attempts','scheduled_attempts','errors')}),flush=True)
    if STATE['errors']:
        raise SystemExit(1)

if __name__=='__main__':
    with (COHORT/'.batch.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This batch is already running. Use progress.html.')
        try:
            main()
        finally:
            if (COHORT/'results.json').exists() and (COHORT/'progress.json').exists():
                from finalize_balance import finalize
                finalize()
