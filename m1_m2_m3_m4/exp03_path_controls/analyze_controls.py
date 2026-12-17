"""Analyse paired A-H scores and the complete T by q design on top of W."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmark_controls import SEEDS, SETS, directory, history
from control_policy import ACTIVE
from analyze_paths import write

ORDER = 'ABCDEFGH'
CONTRASTS = [('B','A'), ('C','A'), ('D','A'), ('E','A'), ('F','A'), ('G','A'), ('H','A'),
             ('C','B'), ('D','B'), ('E','C'), ('E','D'), ('E','B'), ('D','C'), ('F','E'),
             ('E','G'), ('E','H'), ('H','G'), ('D','G'), ('D','H'), ('C','G')]


def read_runs(root):
    logs, training = {}, []
    for g in ORDER:
        for seed in SEEDS:
            h = history(root, g, seed)
            logs[g,seed] = h
            best = min(h,key=lambda r:r['rcf'])
            cfg = json.loads((directory(root,g,seed)/'config.json').read_text())
            training.append(dict(group=g,seed=seed,parameters=cfg['parameters'],active=ACTIVE[g],
                                 best_step=best['update'],best_val=best['rcf'],last_val=h[-1]['rcf'],
                                 **{k:h[-1][k] for k in ('episodes','transitions','seconds','peak_MiB')}))
    write(root/'training.csv', training)
    ids = sorted((f,n,f'test_{n}_{f}_{i}') for f,n in SETS for i in range(200 if n<=50 else 100))
    tables = {}
    with (root/'scores.csv').open() as f:
        for r in csv.DictReader(f):
            group, seed, tag = r['group'],int(r['seed']),r['checkpoint']
            h = logs[group,seed]
            assert tag in ('best','last')
            assert int(r['update']) == (min(h,key=lambda z:z['rcf'])['update'] if tag=='best' else 2500)
            key = r['family'],int(r['N']),r['id']
            table = tables.setdefault((tag, group, seed), {})
            assert key not in table
            table[key] = float(r['rcf'])
    assert len(tables)==2*len(ORDER)*len(SEEDS) and all(sorted(t)==ids for t in tables.values())
    scores = {tag:np.array([[[tables[tag,g,s][i] for i in ids] for s in SEEDS] for g in ORDER])
              for tag in ('best','last')}
    for z in scores.values():
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
    return logs, ids, scores


def factorial(x):
    # x is [group, seed or draw]. Lower RCF is better. All effects on the RCF scale.
    b,c,d,e = x[1:5]
    return {'T_without_q':b-c, 'T_with_q':d-e, 'q_without_T':b-d, 'q_with_T':c-e,
            'T_average':.5*((b-c)+(d-e)), 'q_average':.5*((b-d)+(c-e)),
            'interaction':(d-e)-(b-c), 'total':b-e}


def analyse(root):
    logs, ids, scores = read_runs(root)
    fam = np.array([r[0] for r in ids])
    size = np.array([r[1] for r in ids])
    masks = {'all':np.ones(len(ids),bool),'er':fam=='er','ba':fam=='ba'}
    masks.update({str(n):size==n for n in np.unique(size)})
    masks.update({f'{f}_{n}':(fam==f)&(size==n) for f,n in SETS})
    rng = np.random.default_rng(42319)
    weights = np.zeros((4000,len(ids)))
    for f,n in sorted(SETS):
        mask = masks[f'{f}_{n}']
        m = mask.sum()
        weights[:,mask] = rng.multinomial(m,np.ones(m)/m,size=len(weights))
    means, pairs, effects = [], [], []
    for tag,z in scores.items():
        for subset,mask in masks.items():
            seeds = z[:,:,mask].mean(2)
            avg = seeds.mean(1)
            draws = z[:,:,mask].mean(1) @ weights[:,mask].T / mask.sum()
            for i,g in enumerate(ORDER):
                means.append(dict(checkpoint=tag,subset=subset,group=g,graphs=int(mask.sum()),
                                  rcf=avg[i],**dict(zip(map(str,SEEDS),seeds[i]))))
            for g,base in CONTRASTS:
                i, j = ORDER.index(g), ORDER.index(base)
                changes = 100*(1-seeds[i]/seeds[j])
                lo, hi = np.percentile(100*(1-draws[i]/draws[j]),[2.5,97.5])
                pairs.append(dict(checkpoint=tag,subset=subset,group=g,control=base,rcf=avg[i],
                                  reference=avg[j],reduction_pct=100*(1-avg[i]/avg[j]),ci_low=lo,
                                  ci_high=hi,wins=int((changes>0).sum()),**dict(zip(map(str,SEEDS),changes))))
            by_seed, boot = factorial(seeds), factorial(draws)
            np.testing.assert_allclose(boot['T_average']+boot['q_average'],boot['total'],atol=1e-14)
            for name,values in by_seed.items():
                lo,hi = np.percentile(boot[name],[2.5,97.5])
                effects.append(dict(checkpoint=tag,subset=subset,effect=name,rcf_gain=values.mean(),
                                    ci_low=lo,ci_high=hi,**dict(zip(map(str,SEEDS),values))))
    write(root/'means.csv',means)
    write(root/'paired.csv',pairs)
    write(root/'factorial.csv',effects)
    for r in pairs:
        if r['subset']=='all' and r['checkpoint']=='best':
            print('{group} vs {control}  {rcf:.7f}  {reduction_pct:+.3f}% '
                  '[{ci_low:+.3f}, {ci_high:+.3f}]  {wins}/3'.format(**r))
    for r in effects:
        if r['subset']=='all' and r['checkpoint']=='best':
            print('{effect}  {rcf_gain:+.7f}  [{ci_low:+.7f}, {ci_high:+.7f}]'.format(**r))
    plot(root, pairs, means)


def plot(root, pairs, means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes = plt.subplots(1,2,figsize=(12,5.1),gridspec_kw={'width_ratios':[1,1.05]},
                            constrained_layout=True)
    labels = ['A   Original', 'B   W', 'C   W + T', 'D   W + q', 'E   Local', 'F   Full',
              'G   Capacity control', 'H   Unit-weight local']
    colors = ['#545f70','#545f70','#516bb2','#516bb2','#00786b','#00786b','#a45c26','#a45c26']
    rows = [r for r in means if r['subset']=='all' and r['checkpoint']=='best']
    for i,r in enumerate(rows):
        vals = [r[str(s)] for s in SEEDS]
        axes[0].plot([min(vals),max(vals)],[i,i],lw=1.5,color=colors[i],alpha=.5)
        axes[0].scatter(vals,[i]*3,color=colors[i],s=18,alpha=.5)
        axes[0].scatter(r['rcf'],i,color=colors[i],marker='D',s=48,edgecolor='white',zorder=3)
    axes[0].set(yticks=range(len(labels)),yticklabels=labels,title='Test RCF by training seed',
                xlabel='Lower is better    /    diamonds show the mean')
    select = [('C','B','Add T to W'), ('E','D','Add T to W + q'), ('D','B','Add q to W'),
              ('E','C','Add q to W + T'), ('G','A','Extra capacity'),
              ('H','G','Unit paths vs capacity'), ('E','G','Local vs capacity'), ('E','H','Real vs unit weights')]
    for i,(g,base,label) in enumerate(select):
        r = next(r for r in pairs if (r['checkpoint'],r['subset'],r['group'],r['control'])==('best','all',g,base))
        x = r['reduction_pct']
        axes[1].errorbar(x,i,xerr=[[x-r['ci_low']],[r['ci_high']-x]],fmt='o',capsize=4,
                         ms=5,color='#516bb2' if i<4 else '#a45c26')
    axes[1].axvline(0,ls='--',lw=1,color='#73808b')
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    axes[1].set(yticks=range(len(select)),yticklabels=[r[2] for r in select],
                title='Paired RCF reduction',xlabel='Positive is better    /    95% graph intervals')
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.18)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=9)
        ax.margins(y=.08,x=.07)
    fig.savefig(root/'comparison.png',dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    analyse(p.parse_args().root)
