"""Schedule the agreed fixed-length runs and publish scalar/plot summaries."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import base64
import csv
import fcntl
import html
import io
import json
import os
import subprocess
import sys
import threading
import time

STUDY=Path(__file__).resolve().parent
STATE='preparing'
ACTIVE={}
ERRORS=[]
DECISIONS={}
LOCK=threading.Lock()

def atomic(path,data):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(data if isinstance(data,str) else json.dumps(data,indent=2)+'\n')
    os.replace(temporary,path)

def number(value,fmt='.10g'):
    return '—' if value is None else format(value,fmt)

def read_results(settings):
    rows=[]
    winners=[]
    for case in settings['cases']:
        for n in case['n_values']:
            directory=STUDY/case['key']/f'n{n}'
            meta=directory/'best.json'
            if meta.exists():
                item=json.loads(meta.read_text())
                winners.append(dict(case=case,n=n,p=item['p'],ci=item['ci'],seed=item['seed'],phase=item['phase'],epoch=item['epoch']))
            for seed in settings['initial_seeds']+settings['extra_seeds']:
                path=directory/f'seed{seed}/result.json'
                if path.exists():rows.append(json.loads(path.read_text()))
    return rows,winners

def charts(settings,winners,plt):
    for channel in ['Depol','TwoPauli','IndepXZ','GAD','Dephrasure']:
        cases=[c for c in settings['cases'] if c['channel']==channel]
        present=[c for c in cases if any(w['case']['key']==c['key'] for w in winners)]
        if not present:continue
        columns=2 if len(cases)==4 else min(3,len(cases))
        lines=(len(cases)+columns-1)//columns
        fig,axes=plt.subplots(lines,columns,figsize=(6*columns,4.3*lines),squeeze=False,constrained_layout=True)
        for axis,case in zip(axes.flat,cases):
            points=sorted([w for w in winners if w['case']['key']==case['key']],key=lambda w:w['n'])
            symbol='gamma' if channel=='GAD' else 'p'
            if points:
                axis.plot([w['n'] for w in points],[w['p'] for w in points],'o-',color='#0072b2',linewidth=1.3)
                for w in points:
                    axis.annotate(f"{w['p']:.9f}\nCI={w['ci']:.4g}",(w['n'],w['p']),
                        xytext=(0,12),textcoords='offset points',ha='center',fontsize=8,
                        bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
                axis.margins(x=.16,y=.35)
            else:
                axis.text(.5,.5,'Awaiting positive-CI results',transform=axis.transAxes,ha='center',color='#666')
            axis.set(title=case['key'],xlabel='Channel uses n',ylabel=f'Highest positive {symbol}',xticks=case['n_values'])
            axis.ticklabel_format(axis='y',useOffset=False,style='plain')
            axis.grid(alpha=.2)
        for axis in list(axes.flat)[len(cases):]:axis.set_visible(False)
        fig.suptitle(f'{channel} — best observed thresholds; CI in bits',fontweight='bold')
        temporary=STUDY/f'{channel}_threshold_vs_n.tmp.png'
        fig.savefig(temporary,dpi=140,metadata={'Software':None});plt.close(fig)
        os.replace(temporary,STUDY/f'{channel}_threshold_vs_n.png')

def render(settings,plt=None,redraw=False):
    results,winners=read_results(settings)
    with LOCK:
        active=list(ACTIVE.values());decisions=dict(DECISIONS);errors=list(ERRORS)
    scheduled=settings['initial_attempts']+len(decisions)*len(settings['extra_seeds'])
    status=dict(state=STATE,completed_attempts=len(results),scheduled_attempts=scheduled,
        initial_attempts=settings['initial_attempts'],extra_setting_n_pairs=len(decisions),active=active,errors=errors)
    atomic(STUDY/'progress.json',status)
    atomic(STUDY/'results.json',results)
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=['channel','N','q','n','threshold_p','ci','seed','phase','epoch'])
    writer.writeheader()
    writer.writerows(dict(channel=w['case']['channel'],N=w['case'].get('N'),q=w['case'].get('q'),n=w['n'],threshold_p=w['p'],ci=w['ci'],seed=w['seed'],phase=w['phase'],epoch=w['epoch']) for w in winners)
    atomic(STUDY/'thresholds.csv',stream.getvalue())
    by={(w['case']['key'],w['n']):w for w in winners}
    summaries=[]
    for channel in ['Depol','TwoPauli','IndepXZ','GAD','Dephrasure']:
        lines=[]
        for case in [c for c in settings['cases'] if c['channel']==channel]:
            for n in case['n_values']:
                key=case['key'];w=by.get((key,n))
                done=[r for r in results if r['case']['key']==key and r['n']==n]
                count=3+(3 if f'{key}/n{n}' in decisions else 0)
                model='—' if w is None else f'<a href="{key}/n{n}/best.pt">★ seed {w["seed"]}</a>'
                lines.append(f'<tr><td>{key}</td><td>{n}</td><td>{len(done)}/{count}</td><td>{number(None if w is None else w["p"],".11f")}</td><td>{number(None if w is None else w["ci"],".7g")}</td><td>{model}</td></tr>')
        plot=STUDY/f'{channel}_threshold_vs_n.png'
        image=f'<img loading="lazy" src="{plot.name}?v={len(results)}">' if plot.exists() else '<p>Plot appears as results arrive.</p>'
        summaries.append(f'<h2>{channel}: threshold versus n</h2>'+image+'<div class="scroll"><table><tr><th>Setting</th><th>n</th><th>Completed</th><th>Highest p / gamma</th><th>CI there (bits)</th><th>Winning params + nn_state</th></tr>'+''.join(lines)+'</table></div>')
    fragment='<p>Observed positive-CI lower bounds, requiring CI &gt;1e-7 bits. ★ identifies the highest-threshold seed for each setting/n; the checkpoint also contains its normalized nn_state.</p>'+''.join(summaries)
    atomic(STUDY/'summary.html',fragment)
    cards=[]
    for job in active:
        relative=f"{job['case']}/n{job['n']}/seed{job['seed']}"
        path=STUDY/relative/'progress.json'
        live=json.loads(path.read_text()) if path.exists() else {}
        image=f'<img src="{relative}/live_convergence.png?v={live.get("epoch",0)}">' if (STUDY/relative/'live_convergence.png').exists() else ''
        cards.append(f'<article><h2>{job["case"]}, n={job["n"]}, seed {job["seed"]}</h2>'
            f'<p><b>{live.get("phase","Starting")}</b> · update {live.get("epoch",0)} · p/gamma={number(live.get("p"),".11f")} · CI={number(live.get("current_ci"),".7g")} bits</p>'
            f'<p>Highest positive parameter this seed: {number(live.get("threshold_p"),".11f")}; CI={number(live.get("threshold_ci"),".7g")}</p>'
            f'<p><a href="{relative}/progress.html">Live convergence and CI log</a></p>{image}</article>')
    style='<style>body{font:16px system-ui;max-width:1500px;margin:2em auto;padding:0 1em;color:#172a3c}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}th,td{padding:.45em .8em;border-bottom:1px solid #dbe2e8;text-align:left}th{background:#f1f5f8}img{max-width:100%;height:auto}.scroll{overflow:auto}.active{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:1.5em}article{border:1px solid #dbe2e8;padding:1em;border-radius:8px}summary{cursor:pointer;margin:.7em 0}.winner{border-left:4px solid #bd8b00;padding-left:1em}</style>'
    header=f'<h1>Threshold optimization 2</h1><p><b>{STATE}</b> · <b>{len(results)}/{scheduled}</b> scheduled attempts complete · 246 initial attempts · {len(decisions)} setting/n pairs assigned extra seeds. Refreshes every 15 seconds.</p>'
    header+='<p>Current raw RBM, m=1, 12 hidden nodes. Exactly <b>2,000 Bee → 1,000 Adam</b> updates per seed. Bee: 8 sites, 40 global scouts, local recruits 6/8, stagnation limit 100. No warmup or plateau stopping. Two workers, one numerical thread each. The p_max CI study follows this threshold study.</p>'
    header+='<p><a href="plots.html">All completed run plots ★</a> · <a href="thresholds.csv">Best-state CSV</a> · <a href="threshold_run.ipynb">Recorded notebook</a> · <a href="study.json">Exact configuration</a> · <a href="retry_decisions.json">Extra-seed decisions</a></p>'
    if errors:header+='<p>Failed attempts: '+html.escape(', '.join(errors))+'. Their task errors are saved with the attempts.</p>'
    page='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="15"><title>Threshold optimization 2 — live</title>'+style+header+'<div class="active">'+''.join(cards)+'</div>'+fragment
    atomic(STUDY/'progress.html',page)
    gallery=[]
    for result in results:
        key,n,seed=result['case']['key'],result['n'],result['seed']
        w=by.get((key,n));star=w is not None and w['seed']==seed
        label=f"{'★ ' if star else ''}{key}, n={n}, seed={seed}; highest p/gamma={number(result['threshold_p'],'.11f')}; CI={number(result['threshold_ci'],'.7g')} bits"
        relative=f'{key}/n{n}/seed{seed}'
        gallery.append(f'<details class="{"winner" if star else ""}"><summary>{html.escape(label)}</summary><a href="{relative}/convergence.png">Open PNG</a> · <a href="{relative}/training.log">CI log</a><br><img loading="lazy" src="{relative}/convergence.png"></details>')
    atomic(STUDY/'plots.html','<!doctype html><meta charset="utf-8"><title>Recorded convergence</title>'+style+'<p><a href="progress.html">← Dashboard</a></p><h1>Completed convergence plots</h1>'+''.join(gallery))
    if redraw and plt is not None:charts(settings,winners,plt)
    return status

def run_one(case,n,seed):
    tag=f'{case["key"]}/n{n}'
    with LOCK:ACTIVE[tag]=dict(case=case['key'],n=n,seed=seed)
    attempt=STUDY/tag/f'seed{seed}'
    attempt.mkdir(parents=True,exist_ok=True)
    with (attempt/'worker_errors.log').open('w') as errors:
        code=subprocess.call([sys.executable,str(STUDY/'production_worker.py'),'--case',case['key'],'--n',str(n),'--seed',str(seed)],
            cwd=STUDY,env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1'),stdout=subprocess.DEVNULL,stderr=errors)
    with LOCK:
        ACTIVE.pop(tag,None)
        if code:ERRORS.append(f'{tag}/seed{seed}')
    if code==0 and (attempt/'worker_errors.log').stat().st_size==0:(attempt/'worker_errors.log').unlink()

def run_cell(settings,case,n):
    tag=f'{case["key"]}/n{n}'
    for seed in settings['initial_seeds']:run_one(case,n,seed)
    meta=STUDY/tag/'best.json'
    best=json.loads(meta.read_text())['p'] if meta.exists() else None
    reference=settings['references'].get(tag)
    weak=best is None or reference is not None and best+settings['rules']['retry_tolerance']<reference['p']
    with LOCK:
        if weak and tag not in DECISIONS:
            DECISIONS[tag]=dict(best_after_initial=best,reference=reference,extra_seeds=settings['extra_seeds'],
                reason='no positive CI' if best is None else 'below recorded reference by more than 2e-6')
            atomic(STUDY/'retry_decisions.json',DECISIONS)
        extra=tag in DECISIONS
    if extra:
        for seed in settings['extra_seeds']:run_one(case,n,seed)

def record_notebook():
    path=STUDY/'threshold_run.ipynb'
    book=json.loads(path.read_text())
    cell=dict(cell_type='code',id='recorded-results',execution_count=1,metadata={},
        source=["display(HTML((HERE/'summary.html').read_text()))\n"],outputs=[dict(output_type='display_data',metadata={},data={'text/html':(STUDY/'summary.html').read_text(),'text/plain':'Recorded threshold summary.'})])
    for channel in ['Depol','TwoPauli','IndepXZ','GAD','Dephrasure']:
        image=STUDY/f'{channel}_threshold_vs_n.png'
        if image.exists():cell['outputs'].append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(image.read_bytes()).decode(),'text/plain':channel+' thresholds versus n.'}))
    book['cells']=[c for c in book['cells'] if c.get('id')!='recorded-results']+[cell]
    atomic(path,json.dumps(book,indent=1)+'\n')

def main():
    global STATE,DECISIONS
    from production_worker import context
    settings,ns,fingerprint=context()
    if (STUDY/'retry_decisions.json').exists():DECISIONS=json.loads((STUDY/'retry_decisions.json').read_text())
    else:atomic(STUDY/'retry_decisions.json',{})
    STATE='running'
    count=-1
    jobs=[(case,n) for n in range(1,6) for case in settings['cases'] if n in case['n_values']]
    with ThreadPoolExecutor(max_workers=settings['workers']) as pool:
        pending={pool.submit(run_cell,settings,case,n) for case,n in jobs}
        while pending:
            done,pending=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for future in done:future.result()
            current=len(read_results(settings)[0])
            render(settings,ns['plt'],redraw=current!=count)
            count=current
    STATE='finished with failures' if ERRORS else 'finished'
    render(settings,ns['plt'],redraw=True)
    status=render(settings)
    record_notebook()
    print(json.dumps(status),flush=True)

if __name__=='__main__':
    with (STUDY/'.batch.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('This threshold batch is already running.')
        main()
