"""Replot the completed study from retained CSV/JSON files only.

No Torch, model, objective or optimizer imports. This script never trains.
Usage: python make_figures.py --root /path/to/tuning_logs --output /path/to/plots
"""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path('/Users/jacklee/Documents/GitHub/neural-networks/tuning_logs'))
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'figures')
args = parser.parse_args()
ROOT, OUT = args.root, args.output
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 13, 'axes.labelsize': 12, 'legend.fontsize': 10,
    'savefig.dpi': 190, 'axes.formatter.useoffset': False})
COLORS = ['#2166ac', '#c44e52', '#22836d', '#9b6ba8', '#de8a25', '#676767']
SOURCES = {}


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(value) if value not in ('', None) else np.nan


@lru_cache(maxsize=120)
def progress(ident):
    data = rows(ROOT / 'trials' / ident / 'progress.csv')
    return {key: np.array([number(r[key]) for r in data]) for key in data[0]}


def summary(ident):
    return json.loads((ROOT / 'trials' / ident / 'summary.json').read_text())


def save(fig, name, sources, note):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight')
    plt.close(fig)
    SOURCES[name] = {'sources': sources, 'note': note}


def grid(axes):
    for ax in np.asarray(axes).reshape(-1):
        ax.grid(axis='y', alpha=.18)


def ensemble(ax, ids, xkey, ykey, color, label, scale=1, xscale=1, cumulative=False, bin_width=None):
    arrays = []
    for ident in ids:
        p = progress(ident)
        x = p[xkey] / xscale
        y = p[ykey] / scale
        if cumulative:
            y = np.cumsum(y)
        if bin_width is not None:
            bins = np.floor(x / bin_width).astype(int)
            unique = np.unique(bins)
            y = np.array([np.nanmedian(y[bins == b]) for b in unique])
            x = np.array([np.median(x[bins == b]) for b in unique])
        arrays.append((x, y))
    low, high = max(x[0] for x, y in arrays), min(x[-1] for x, y in arrays)
    common = np.linspace(low, high, min(1000, max(len(x) for x, y in arrays)))
    values = np.array([np.interp(common, x, y) for x, y in arrays])
    ax.fill_between(common, values.min(axis=0), values.max(axis=0), color=color, alpha=.08, lw=0)
    ax.plot(common, np.median(values, axis=0), color=color, lw=1.3, label=label)


# 1. Fixed-state controls and saved trained states, without recomputing CI.
data = rows(ROOT / 'resources/reference_curves.csv')
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), layout='constrained')
for i, uses in enumerate([1, 5]):
    selected = [r for r in data if r['n'] == '5' and r['repetition_uses'] == str(uses)]
    x = [float(r['p']) for r in selected]
    y = [float(r['ci_bits']) for r in selected]
    label = 'One-input Bell' if uses == 1 else 'Five-input repetition'
    axes[0].plot(x, y, color=COLORS[i], label=label)
    axes[1].plot(x, y, color=COLORS[i], label=label)
for ax in axes:
    ax.axhline(0, color='black', lw=1)
    ax.set(xlabel='p (fixed weights)', ylabel='CI (bits)')
axes[0].set(xlim=(.02, .064), title='The low-p CI ranking favors Bell')
axes[1].set(xlim=(.0628, .06348), ylim=(-.0045, .0045), title='The threshold ranking favors repetition')
axes[0].legend(loc='lower left')
grid(axes)
save(fig, '01_central_observation', ['resources/reference_curves.csv'],
    'Direct fixed states in the same m=1,n=5 space; not trained discoveries. Curves are recorded evaluations.')


# 2. Matched Adam starts at three n values, all actual epochs retained.
fig, axes = plt.subplots(2, 3, figsize=(10.7, 6), layout='constrained')
ids = []
for col, n in enumerate([3, 5, 7]):
    for color, start in zip(COLORS, [.02, .055, .062]):
        for seed in [4101, 4102]:
            ident = f'E05c_n{n}_p{start}_lr0.01_s{seed}'
            p = progress(ident); ids.append(ident)
            axes[0, col].plot(p['epoch'], p['best_ci'], color=color, lw=.8, alpha=.8,
                label=f'p start={start}' if seed == 4101 else None)
            axes[1, col].plot(p['epoch'], p['p'], color=color, lw=.8, alpha=.8)
    axes[0, col].set(title=f'n={n}; nh={n+1}', yscale='symlog', ylabel='CI after any p change (bits)')
    axes[0, col].set_yscale('symlog', linthresh=1e-7)
    axes[0, col].axhline(0, color='black', lw=.9)
    axes[1, col].set(xlabel='Completed Adam updates', ylabel='p after the update')
    axes[0, col].legend(loc='best')
grid(axes)
save(fig, '02_initial_p_adam', ['trials/' + i + '/progress.csv' for i in ids],
    'Two seeds per start; lr=.01, no added initialization noise. Budgets differ across n; n=7 fits only about 214 updates in its 30-second pilot. Compare starts within n, not completion speed across panels. All actual epochs are shown.')


# 3. Matched Bee cold starts, including failures rather than positive-only medians.
fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.7), layout='constrained')
ids = []
for color, start in zip(COLORS, [.055, .06338, .0634]):
    for kind in ['balanced', 'global']:
        for seed in [6101, 6102, 6103]:
            exp = 'E20' if start == .055 else 'E10'
            ident = f'{exp}_n5_p{start}_{kind}_s{seed}'
            p = progress(ident); ids.append(ident)
            label = f'p start={start}' if kind == 'balanced' and seed == 6101 else None
            axes[0].plot(p['calls']/1000, p['best_ci'], color=color, lw=.7, alpha=.55, label=label)
            axes[1].plot(p['calls']/1000, p['p'], color=color, lw=.7, alpha=.55)
axes[0].set_yscale('symlog', linthresh=1e-7)
axes[0].axhline(0, color='black', lw=.9)
axes[0].set(title='CI during training', xlabel='Objective evaluations (thousands)', ylabel='CI after any p change (bits)')
axes[1].set(title='Late starts never advance', xlabel='Objective evaluations (thousands)', ylabel='p after the update')
axes[0].legend(loc='upper right')
axes[2].bar(range(3), [6, 0, 0], color=COLORS[:3], width=.6)
axes[2].set(xticks=range(3), xticklabels=['.055', '.06338', '.0634'], xlabel='Initial p', ylabel='Runs that produced CI at least 1e-7', ylim=(0, 7), title='Runs with CI at least 1e-7')
for x, v in enumerate([6, 0, 0]):
    axes[2].text(x, v+.15, f'{v}/6', ha='center', fontsize=11)
grid(axes)
save(fig, '03_initial_p_bee', ['matched_initial_p_results.csv'] + ['trials/'+i+'/progress.csv' for i in ids],
    'All 18 n=5,nh=6 runs; 180-second ceilings. Balanced and all-global allocations are pooled for the positive-training count. Positive means CI>=1e-7 at a visited training p, not threshold>=.0634; lower starts did not reach .0634.')


# 4. Same 15 confirmation seeds for the two successful Adam caps.
confirmation = rows(ROOT / 'confirmation_recipe_results.csv')
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6), layout='constrained')
for i, cap in enumerate([.002, .01]):
    selected = [r for r in confirmation if float(r['initial_jitter']) == 0 and float(r['max_p_step']) == cap]
    ids = [r['id'] for r in selected]
    assert len(ids) == 15
    ensemble(axes[0, 0], ids, 'epoch', 'pre_p_ci', COLORS[i], f'max p step={cap}')
    for ident in ids:
        p = progress(ident)
        config = json.loads((ROOT/'trials'/ident/'config.json').read_text())
        old_p = np.r_[config['p_start'], p['p'][:-1]]
        stages = {}
        for noise, ci in zip(old_p, p['pre_p_ci']):
            if np.isfinite(ci):
                stages[noise] = max(stages.get(noise, -np.inf), ci)
        ordered = sorted(stages.items())
        thick = ident.endswith('s10001')
        axes[0, 1].plot([x for x,y in ordered], [y for x,y in ordered], color=COLORS[i],
            lw=1.4 if thick else .6, alpha=1 if thick else .12,
            label=f'max p step={cap}; seed 10001' if thick else None)
    for j, row in enumerate(sorted(selected, key=lambda r:int(r['seed']))):
        offset = (j-7)*.013
        axes[1, 0].scatter(i+offset, float(row['max_training_ci']), color=COLORS[i], s=18)
        axes[1, 1].scatter(i+offset, float(row['threshold_p']), color=COLORS[i], s=18)
    peak = np.median([float(r['max_training_ci']) for r in selected])
    axes[1, 0].plot([i-.15, i+.15], [peak, peak], color='black', lw=1.5)
axes[0, 0].set_yscale('symlog', linthresh=1e-6)
axes[0, 0].axhline(0, color='black', lw=.9)
axes[0, 0].set(title='CI before any p change: median and range', xlabel='Adam updates', ylabel='CI (bits)')
axes[0, 1].set_yscale('symlog', linthresh=1e-6)
axes[0, 1].axhline(0, color='black', lw=.9)
axes[0, 1].set(title='CI vs p during training', xlabel='p before continuation', ylabel='Highest CI reached at each p (bits)')
axes[0, 1].legend(loc='upper right',fontsize=9)
axes[0, 0].legend()
axes[1, 0].set(title='Larger p steps reduced the early CI peak', ylabel='Largest CI seen in training (bits)', xticks=[0, 1], xticklabels=['max step .002', 'max step .01'])
axes[1, 1].axhline(.06345, color='black', lw=.9)
axes[1, 1].set(title='Both caps: 15/15 reached p >= .06345', ylabel='Threshold p (CI at least 1e-7)', xticks=[0, 1], xticklabels=['max step .002', 'max step .01'], ylim=(.0634498, .0634522))
grid(axes)
save(fig, '04_continuation_caps', ['confirmation_recipe_results.csv', 'trials/E15*/progress.csv', 'trials/E17*/progress.csv'],
    'Default initializer,n=5,nh=6,p_start=.02,lr=.03,2000 updates. Left curve spans15 matched seeds. CI-vs-p uses the largest policy CI at each pre-change p; weights change between stages. Thin lines are15 seeds,thick lines the matched seed10001. Bottom p values retain original1e-6 screening brackets. pre_p_ci is policy CI before any p change.')


# 5. Warmup and fixed-low-p controls, default initialization only.
fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.9), layout='constrained')
arms = [('reference', 'No warmup'), ('warmup25', '25 warmup'), ('warmup100', '100 warmup'), ('warmup500', '500 warmup'), ('fixed_p002', 'Fixed p=.02')]
ids = []
for i, (variant, label) in enumerate(arms):
    selected = [f'E14_n5_adam_j0_{variant}_s{s}' for s in [8101, 8102, 8103]]
    ids += selected
    # Warmup rows have no policy CI; use the actual CSV incumbent for those rows.
    for ax, key in zip(axes[:2], ['best_ci', 'p']):
        ensemble(ax, selected, 'epoch', key, COLORS[i], label)
    for j, ident in enumerate(selected):
        axes[2].scatter(i+(j-1)*.13, summary(ident)['threshold_p'], color=COLORS[i], s=25)
axes[0].set_yscale('symlog', linthresh=1e-6)
axes[0].axhline(0, color='black', lw=.9)
axes[0].set(title='Warmup raised CI at low p', xlabel='Adam updates', ylabel='CI after any p change (bits)')
axes[1].set(title='p reached during training', xlabel='Adam updates', ylabel='p after the update')
axes[2].axhline(.0634, color='black', lw=.9)
axes[2].set(title='All three seeds shown', ylabel='Threshold p (CI at least 1e-7)', xticks=range(5), xticklabels=['0', '25', '100', '500', 'Fixed'], xlabel='Warmup updates / fixed-p control', ylim=(.0625, .06348))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=10)
grid(axes)
save(fig, '05_warmup', ['trials/'+i+'/progress.csv' for i in ids],
    'n=5,nh=6,default initializer,p_start=.02,lr=.03,2000 total updates. Continuation cap=.002. Range bands span the same three seeds. Fixed-p control has no continuation. Warmup25 reaches .0634 but its fine threshold trails no-warmup; warmup100/500 and fixed p miss it.')


# 6. Breadth over time from the existing aggregate logs, not candidate weights.
arms = [('balanced_5sites', 'Balanced 5 sites'), ('concentrated_3sites', 'Concentrated 3'), ('many_8sites', '8 sites'), ('scout_heavy', 'Scout-heavy'), ('global_only', 'Global-only'), ('local_only', 'No scouts; restarts remain')]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.3), layout='constrained')
ids = []
for i, (variant, label) in enumerate(arms):
    selected = [f'E03_n5_{variant}_s{s}' for s in [4101, 4102]]; ids += selected
    config = json.loads((ROOT/'trials'/selected[0]/'config.json').read_text())
    sites = config['optimizer']['n_sites']
    ensemble(axes[0, 0], selected, 'calls', 'parameter_site_rms', COLORS[i], label, scale=20, xscale=1000, bin_width=1)
    ensemble(axes[0, 1], selected, 'calls', 'site_ci_std', COLORS[i], label, xscale=1000, bin_width=1)
    ensemble(axes[1, 0], selected, 'calls', 'mean_radius', COLORS[i], label, xscale=1000, bin_width=1)
    ensemble(axes[1, 1], selected, 'calls', 'restart_count', COLORS[i], label, scale=sites, xscale=1000, cumulative=True)
axes[0, 0].set(title='Spread of parameters across sites', ylabel='Spread of site parameters / allowed range')
axes[0, 1].set_yscale('symlog', linthresh=1e-7)
axes[0, 1].set(title='CI spread across the site centers', ylabel='Standard deviation of site-center CI (bits)')
axes[1, 0].set(title='Neighborhood sizes', ylabel='Mean absolute radius')
axes[1, 1].set(title='Sites restarted during the search', ylabel='Total restarts / number of sites')
axes[1, 1].set_yscale('symlog', linthresh=1)
for ax in axes.flat: ax.set_xlabel('Objective evaluations (thousands)')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=10)
grid(axes)
save(fig, '06_bee_breadth', ['trials/'+i+'/progress.csv' for i in ids],
    'n=5,nh=6,p_start=.055,bounds +/-10,32 candidates/update,90-second ceilings,seeds4101/4102. Spread/radius use 1000-call-bin medians per run, then paired medians/ranges. Restart counts are cumulative. Curves end at the shorter run. No-scout allocation still has abandonment restarts. Retained-site spread is not whole-proposal spread; narrow CI does not establish parameter or physical-state convergence.')


# 7. Matched architecture comparisons, all successes and failures shown.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout='constrained')
widths = rows(ROOT/'adam_width_results.csv')
for j, seed in enumerate(range(10001, 10011)):
    selected = sorted([r for r in widths if int(r['seed']) == seed], key=lambda r:int(r['nh']))
    axes[0].plot(range(3), [float(r['threshold_p']) for r in selected], color='.75', lw=.7, zorder=1)
for i, nh in enumerate([3, 6, 12]):
    selected = sorted([r for r in widths if int(r['nh']) == nh], key=lambda r:int(r['seed']))
    for j, r in enumerate(selected):
        axes[0].scatter(i+(j-4.5)*.022, float(r['threshold_p']), color=COLORS[i], s=23, zorder=3)
    hits = sum(float(r['threshold_p']) >= .0634 for r in selected)
    axes[0].text(i, .063485, f'{hits}/10', ha='center', fontsize=10)
axes[0].axhline(.0634, color='black', lw=.8)
axes[0].set(title='n=5 Adam: ten runs per hidden-node count', xticks=range(3), xticklabels=['nh=3', 'nh=6', 'nh=12'], ylabel='Threshold p (CI at least 1e-7)', ylim=(.06275, .06353))
long = rows(ROOT/'long_width_matched_calls.csv')
for j, seed in enumerate([9101, 9102]):
    selected = sorted([r for r in long if int(r['seed']) == seed], key=lambda r:int(r['nh']))
    axes[1].plot(range(3), [float(r['threshold_p']) for r in selected], marker=['o','s'][j], color=COLORS[j], lw=1, label=f'Seed {seed}')
axes[1].axhline(.0634, color='black', lw=.8)
axes[1].set(title='n=7 Bee: two runs per hidden-node count', xticks=range(3), xticklabels=['nh=4', 'nh=8', 'nh=16'], ylabel='Threshold after 60,000 objective evaluations', ylim=(.06334, .06348))
axes[1].legend()
grid(axes)
save(fig, '07_widths', ['adam_width_results.csv','long_width_matched_calls.csv'],
    'Left: same ten seeds,2000 Adam updates,lr=.03,p_start=.02,cap=.01; all thirty fine-checked observations. Right: actual incumbents after the last completed update at/below60000 calls; six fine checks, before local finishes. Only two n=7 seeds, not a general width ranking.')


# 8. Finishing improves precision; it does not guarantee a different basin.
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), layout='constrained')
prefixes = [r for r in rows(ROOT/'refinement_prefixes.csv') if r['trial'].startswith('E05b_n5_best_bee_lr')]
for i, lr in enumerate(sorted({float(r['lr']) for r in prefixes})):
    selected = sorted([r for r in prefixes if float(r['lr']) == lr], key=lambda r:int(r['epoch']))
    axes[0].plot([int(r['epoch']) for r in selected], [float(r['threshold_p']) for r in selected], '.-', color=COLORS[i], label=f'lr={lr}', lw=1.2)
axes[0].set(title='n=5: extra Adam training', xlabel='Additional Adam updates at fixed p', ylabel='Threshold p (CI at least 1e-7)', xlim=(0, 1000), ylim=(.0634484, .0634522))
axes[0].legend()
finishes = rows(ROOT/'long_refinement_results.csv')
for i, nh in enumerate([4, 8, 16]):
    selected = [r for r in finishes if int(r['nh']) == nh]
    for r in selected:
        axes[1].scatter(float(r['parent_witness_fine_p']), float(r['gain_in_p'])*1e6, color=COLORS[i], s=45, marker='o')
    axes[1].scatter([], [], color=COLORS[i], s=40, label=f'nh={nh}')
axes[1].set(title='n=7: 300 extra Adam updates', xlabel='Threshold before Adam refinement', ylabel='Increase in threshold p (millionths)')
axes[1].set_xticks([.063375, .063450])
axes[1].legend()
grid(axes)
save(fig, '08_refinement', ['refinement_prefixes.csv','long_refinement_results.csv'],
    'Left: saved lr=.003/.01/.03 prefix checks from the SAME n=5 parent, fixed p=.0634; these are not independent seeds. The .001 trial was tested but has no saved prefix series in this table. Right: fixed p=parent coarse threshold-5e-5,lr=.03,300 updates,all six n=7 parents. Lower basins remain near.0633766; stronger basins approach.063452. Parent search budgets differ across widths.')


# 9. Learned records versus transfers, and measured evaluation scaling.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout='constrained')
best = [r for r in rows(ROOT/'verified_best_by_n.csv') if r['m']=='1']
for r in best:
    n=int(r['n']); transfer=n>=8
    axes[0].scatter(n,float(r['threshold_p']),s=70,facecolor='none' if transfer else COLORS[0],edgecolor=COLORS[0],lw=1.3)
axes[0].axhline(.06345201015472414,color=COLORS[1],ls='--',lw=1,label='Five-input repetition code')
axes[0].set(title='Best threshold found at each n',xlabel='n (m=1)',ylabel='Best verified threshold p',xticks=range(1,10),ylim=(.06303,.06350))
axes[0].legend(handles=[Line2D([],[],marker='o',ls='',color=COLORS[0],label='Trained from a new random initialization'),Line2D([],[],marker='o',ls='',markerfacecolor='none',color=COLORS[0],label='Copied from a smaller trained model'),Line2D([],[],ls='--',color=COLORS[1],label='Five-input repetition code')],loc='lower right')
resources=[r for r in rows(ROOT/'resources/resource_measurements.csv') if r['m']=='1' and r['method']=='local' and r['status']=='ok']
resources=sorted(resources,key=lambda r:int(r['n']))
axes[1].plot([int(r['n']) for r in resources],[float(r['value_seconds']) for r in resources],'o-',color=COLORS[0],label='One CI value')
axes[1].plot([int(r['n']) for r in resources],[float(r['weights_grad_seconds']) for r in resources],'s-',color=COLORS[1],label='Weight gradient, including forward')
axes[1].set(yscale='log',xlabel='n (m=1, nh=12)',ylabel='Seconds; logarithmic axis',title='Time for one CI value or gradient',xticks=range(1,11))
axes[1].legend()
grid(axes)
save(fig,'09_scaling',['verified_best_by_n.csv','resources/resource_measurements.csv'],
    'Best weights are not hyperparameter success-rate estimates. n=8/9 records are exact transfers. Resource costs use the validated study-local evaluator,CPU float64/complex128,one Torch thread; n=10 has one timing sample per mode. No n=30 run was performed.')


# 10. Wide proposal coordinates are not useful state-space coverage by themselves.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout='constrained')
proposal = json.loads((ROOT/'resources/proposal_diagnostics.json').read_text())
for i, bound in enumerate([10, 20]):
    item = next(r for r in proposal['summary'] if r['bound'] == bound)
    values = [item['reference_entropy_below_cutoff'], item['ci_within_zero_tolerance']]
    axes[0].bar(np.arange(2)+(i-.5)*.32, values, width=.3, color=COLORS[i], label=f'Bounds +/-{bound}')
    for j,v in enumerate(values): axes[0].text(j+(i-.5)*.32,v+13,str(v),ha='center',fontsize=11)
axes[0].set(title='Most wide draws had nearly pure reference states',xticks=range(2),xticklabels=['S(R) < .01 bits','abs(CI) < 1e-10'],ylabel='Candidates out of the same 1,000 vectors',ylim=(0,1030))
axes[0].legend(loc='upper right')
selected = {}
for path in (ROOT/'trials').glob('*/config.json'):
    c=json.loads(path.read_text()); o=c['optimizer']; p=c.get('policy') or {}
    if c['experiment'] not in ['E03','E06a'] or c['n']!=5 or c.get('m',1)!=1 or c['nh']!=6 or c['p_start']!=.055:continue
    bound=o.get('max_param_value')
    same=(o.get('n_sites')==5 and o.get('n_elite_sites')==1 and o.get('n_foragers_site')==4 and o.get('n_foragers_elite')==8 and o.get('n_scouts')==8 and o.get('stagnation_limit')==20 and o.get('shrink_factor')==.1 and o.get('init_spread')==1.5 and p.get('max_step')==.002 and bound in [10,20] and abs(o['initial_ngh']*bound-1)<1e-10)
    if same:selected[(bound,c['seed'])]=c['id']
assert len(selected)==10,selected
for j,seed in enumerate([4101,4102,5101,5102,5103]):
    ys=[summary(selected[(bound,seed)])['threshold_p'] for bound in [10,20]]
    axes[1].plot([0,1],ys,color='.7',lw=.8,zorder=1)
    for i,y in enumerate(ys):axes[1].scatter(i+(j-2)*.025,y,color=COLORS[i],s=30,zorder=2)
axes[1].axhline(.0634,color='black',lw=.8)
axes[1].set(title='Only one of five +/-20 runs reached .0634',xticks=[0,1],xticklabels=['Bounds +/-10','Bounds +/-20'],ylabel='Threshold p (CI at least 1e-7)',ylim=(.06327,.06348))
grid(axes)
save(fig,'10_proposal_quality',['resources/proposal_diagnostics.json']+['trials/'+ident+'/summary.json' for ident in selected.values()],
    'Left:1000 actual uniform +/-20 scouts from one E10 run,paired with those same vectors scaled to +/-10; CI tested at.0634,neither set positive. Right:five matched seeds at n=5,nh=6,p_start=.055,radius1,90-second ceilings. Range changes proposal distribution,not just numerical step size. These are separate comparisons,not a causal link between a given scout and a given final threshold.')

(OUT/'plot_sources.json').write_text(json.dumps(SOURCES,indent=2)+'\n')
print(json.dumps({'plots':len(SOURCES),'output':str(OUT),'training_performed':False}))
