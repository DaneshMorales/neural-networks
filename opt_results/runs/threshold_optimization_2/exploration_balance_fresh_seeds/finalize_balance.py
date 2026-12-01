"""Record the completed scalar comparison and chart in the run notebook."""
from pathlib import Path
import base64
import fcntl
import html
import json
import os
import statistics

COHORT=Path(__file__).resolve().parent

def atomic(path,text):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(text)
    os.replace(temporary,path)

def number(x,fmt='.10g'):
    return '—' if x is None else format(x,fmt)

def finalize():
    snapshot=json.loads((COHORT/'input_snapshot.json').read_text())
    rows=json.loads((COHORT/'results.json').read_text())
    state=json.loads((COHORT/'progress.json').read_text())
    seed_count=len(snapshot['seeds'])
    summaries=[]
    table=[]
    for name,profile in snapshot['profiles'].items():
        done=[r for r in rows if r['profile']==name and r['state']=='complete']
        positive=[r for r in done if r.get('threshold_p') is not None]
        successes=[r for r in positive if r['threshold_p']>=snapshot['target_p']]
        best=max(positive,key=lambda r:(r['threshold_p'],r['threshold_ci']),default=None)
        summary=dict(profile=name,label=profile['label'],completed=len(done),target_successes=len(successes),
            median_p=statistics.median(r['threshold_p'] for r in positive) if positive else None,
            min_p=min((r['threshold_p'] for r in positive),default=None),
            max_p=None if best is None else best['threshold_p'],
            ci_at_max_p=None if best is None else best['threshold_ci'],
            best_seed=None if best is None else best['seed'],
            median_ci_calls_to_target=statistics.median(r['optimizer_ci_calls_to_target'] for r in successes) if successes else None,
            median_seconds=statistics.median(r['elapsed_seconds'] for r in done) if done else None)
        summaries.append(summary)
        checkpoint='—' if best is None else f'<a href="{best["folder"]}/../best.pt">seed {best["seed"]} ★</a>'
        table.append('<tr>'+''.join(f'<td>{v}</td>' for v in [html.escape(profile['label']),f'{len(done)}/{seed_count}',
            f'{len(successes)}/{seed_count}',number(summary['median_p'],'.11f'),number(summary['min_p'],'.11f'),
            number(summary['max_p'],'.11f'),number(summary['ci_at_max_p'],'.7g'),
            number(summary['median_ci_calls_to_target'],',.0f'),checkpoint])+'</tr>')
    all_positive=[r for r in rows if r['state']=='complete' and r.get('threshold_p') is not None]
    strongest=max(all_positive,key=lambda r:(r['threshold_p'],r['threshold_ci']),default=None)
    reliable=[s for s in summaries if s['completed']==seed_count and s['target_successes']==seed_count]
    fastest=min(reliable,key=lambda s:s['median_ci_calls_to_target'],default=None)
    findings=[]
    if strongest is not None:
        findings.append(f"Highest observed threshold: <b>{html.escape(strongest['profile_label'])}, seed {strongest['seed']}</b>; p={strongest['threshold_p']:.11f}, CI={strongest['threshold_ci']:.7g} bits.")
    if fastest is not None:
        findings.append(f"Fewest median CI evaluations to the target among settings reaching p≥0.06345 in all five seeds: <b>{html.escape(fastest['label'])}</b>, {fastest['median_ci_calls_to_target']:,.0f} calls.")
    else:
        findings.append('No setting reached p≥0.06345 in all five completed seeds. Compare the success counts and achieved thresholds before choosing a production configuration.')
    tolerance_checks=[]
    for scouts in [40,50]:
        a={r['seed']:r for r in rows if r['profile']==f'g{scouts}_t100' and r['state']=='complete'}
        b={r['seed']:r for r in rows if r['profile']==f'g{scouts}_t200' and r['state']=='complete'}
        paired=sorted(a.keys()&b.keys())
        if paired:
            same=all((a[k].get('threshold_p'),a[k].get('threshold_ci'),a[k].get('optimizer_ci_calls'))==
                     (b[k].get('threshold_p'),b[k].get('threshold_ci'),b[k].get('optimizer_ci_calls')) for k in paired)
            tolerance_checks.append(dict(global_scouts=scouts,paired_seeds=paired,identical_endpoints_and_ci_calls=same))
            if same:
                findings.append(f'With {scouts} global scouts, tolerance 100 and 200 produced identical threshold/CI endpoints and evaluation counts for the {len(paired)} paired seeds tested. This comparison shows no endpoint benefit from raising tolerance to 200.')
    body=f'<h1>Bee exploration balance — recorded results</h1><p>Batch status: <b>{html.escape(state["state"])}</b>. {state["completed_attempts"]}/10 fresh attempts recorded. No previous runs are reused in this batch.</p>'
    body+=''.join('<p>'+f+'</p>' for f in findings)
    body+='''<p>Each new attempt used 1,000 Bee updates, with no Adam or warmup. Model, objective and continuation matched the verified Playground control. Two workers ran concurrently, with one thread each. All five seeds are new to this comparison and paired across the two settings. Every model and Bee population was initialized afresh.</p>
<table><tr><th>Profile</th><th>Complete</th><th>p≥0.06345</th><th>Median p</th><th>Minimum p</th><th>Highest p</th><th>CI at highest p</th><th>Median calls to target, successful runs</th><th>Best params + nn_state</th></tr>'''+''.join(table)+'''</table>
<p>Thresholds require CI&gt;1e-7 bits. Medians of target costs use successful seeds only; always read them alongside success counts. No statistical claim beyond these five fresh seeds is implied. ★ marks each profile’s highest-threshold seed.</p>
<p><a href="progress.html">All per-seed numbers, convergence plots and CI logs</a> · <a href="results.csv">Scalar CSV</a> · <a href="input_snapshot.json">Frozen settings and source hashes</a></p>'''
    combined=snapshot['historical_results']+[r for r in rows if r['state']=='complete']
    combined_summary=[]
    combined_table=[]
    for name,profile in snapshot['profiles'].items():
        observed=[r for r in combined if r['profile']==name]
        assert len({r['seed'] for r in observed})==len(observed)
        successful=[r for r in observed if r.get('threshold_p') is not None and r['threshold_p']>=snapshot['target_p']]
        ps=[r['threshold_p'] for r in observed if r.get('threshold_p') is not None]
        row=dict(profile=name,seeds_observed=len(observed),target_successes=len(successful),
            median_p=statistics.median(ps) if ps else None,
            median_ci_calls=statistics.median(r['optimizer_ci_calls'] for r in observed))
        combined_summary.append(row)
        combined_table.append(f'<tr><td>{html.escape(profile["label"])}</td><td>{len(successful)}/{len(observed)}</td><td>{number(row["median_p"],".11f")}</td><td>{number(row["median_ci_calls"],",.0f")}</td></tr>')
    atomic(COHORT/'combined_results.json',json.dumps(dict(profiles=combined_summary,results=combined),indent=2)+'\n')
    body+='<h2>Previous three plus five fresh seeds</h2><p>Previous and fresh results are shown separately above. This pooled table counts each seed once.</p><table><tr><th>Profile</th><th>Reached p≥0.06345</th><th>Median highest p</th><th>Median full-run CI calls</th></tr>'+''.join(combined_table)+'</table><p><a href="../exploration_balance/progress.html">Previous comparison</a> · <a href="combined_results.json">Combined scalar records</a></p>'
    style='<style>body{font:16px system-ui;max-width:1450px;margin:2em auto;color:#172a3c;padding:0 1em}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:.5em;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}</style>'
    atomic(COHORT/'assessment.html','<!doctype html><meta charset="utf-8">'+style+body+'<img src="threshold_comparison.png">')
    atomic(COHORT/'assessment.json',json.dumps(dict(state=state['state'],profiles=summaries,tolerance_checks=tolerance_checks),indent=2)+'\n')
    notebook=COHORT/'exploration_balance.ipynb'
    book=json.loads(notebook.read_text())
    cell=dict(cell_type='code',id='recorded-results',metadata={},execution_count=1,
        source=["# Recorded automatically after the batch. Re-run to view the saved comparison.\n",
                "from IPython.display import display, HTML, Image\n",
                "display(HTML((HERE/'assessment.html').read_text()))\n"],
        outputs=[dict(output_type='display_data',metadata={},data={'text/html':style+body,'text/plain':'Recorded Bee exploration comparison.'})])
    chart=COHORT/'threshold_comparison.png'
    if chart.exists():
        cell['outputs'].append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(chart.read_bytes()).decode(),'text/plain':'Achieved thresholds and CI evaluations to target.'}))
    book['cells']=[c for c in book['cells'] if c.get('id')!='recorded-results']+[cell]
    atomic(notebook,json.dumps(book,indent=1)+'\n')
    progress=COHORT/'progress.html'
    text=progress.read_text()
    if 'assessment.html' not in text:
        text=text.replace('<h1>Bee exploration balance</h1>','<h1>Bee exploration balance</h1><p><a href="assessment.html"><b>Recorded final comparison</b></a> · <a href="exploration_balance.ipynb">Notebook with saved results and plot</a></p>')
        atomic(progress,text)
    print('Recorded comparison and chart in exploration_balance.ipynb.',flush=True)

if __name__=='__main__':
    # The coordinator holds an exclusive lock for the entire batch.
    with (COHORT/'.batch.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        finalize()
