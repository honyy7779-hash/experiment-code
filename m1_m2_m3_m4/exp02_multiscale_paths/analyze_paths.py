"""Graph-paired RCF and seed results, stratified by graph family and size."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmark_paths import OLD, SETS, SEEDS

ORDER = ('standard', 'direct', 'local', 'full')
PAIRS = [('full','standard'), ('local','standard'), ('direct','standard'),
         ('local','direct'), ('full','local'), ('full','direct')]


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(root):
    histories, training = {}, []
    for group in ORDER:
        for seed in SEEDS:
            p = (OLD if group == 'standard' else root)/group/str(seed)
            h = list(map(json.loads,(p/'train.jsonl').read_text().splitlines()))
            assert [r['update'] for r in h] == [250,500,1000,1500,2000,2500]
            histories[group,seed] = h
            best = min(h, key=lambda r:r['rcf'])
            training.append(dict(group=group, seed=seed, best_step=best['update'], best_val=best['rcf'],
                                 last_val=h[-1]['rcf'], **{k:h[-1][k] for k in ('episodes','transitions','seconds','peak_MiB')}))
    write(root/'training.csv', training)
    scores = {}
    with (root/'scores.csv').open() as f:
        for r in csv.DictReader(f):
            group,seed,tag = r['group'],int(r['seed']),r['checkpoint']
            h = histories[group,seed]
            assert int(r['update']) == (min(h,key=lambda z:z['rcf'])['update'] if tag=='best' else 2500)
            key = r['family'],int(r['N']),r['id']
            table = scores.setdefault((group,tag,seed),{})
            assert key not in table
            table[key] = float(r['rcf'])
    idx = sorted((f,n,f'test_{n}_{f}_{i}') for f,n in SETS for i in range(200 if n<=50 else 100))
    assert len(scores) == 2*len(ORDER)*len(SEEDS) and all(sorted(t)==idx for t in scores.values())
    fam, size = np.array([i[0] for i in idx]), np.array([i[1] for i in idx])
    masks = {'all':np.ones(len(idx),bool),'er':fam=='er','ba':fam=='ba'}
    masks.update({str(n):size==n for n in np.unique(size)})
    masks.update({f'{f}_{n}':(fam==f)&(size==n) for f,n in SETS})
    rng = np.random.default_rng(42319)
    weights = np.zeros((4000,len(idx)))
    for f,n in sorted(SETS):
        mask = masks[f'{f}_{n}']
        m = mask.sum()
        weights[:,mask] = rng.multinomial(m,np.ones(m)/m,size=len(weights))
    means, comparisons = [], []
    for tag in ('best','last'):
        z = np.array([[[scores[g,tag,s][i] for i in idx] for s in SEEDS] for g in ORDER])
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
        for name,mask in masks.items():
            per_seed = z[:,:,mask].mean(2)
            avg = per_seed.mean(1)
            draws = weights[:,mask]@z[:,:,mask].mean(1).T
            for i,g in enumerate(ORDER):
                means.append(dict(checkpoint=tag,subset=name,group=g,graphs=int(mask.sum()),
                                  rcf=avg[i],**dict(zip(map(str,SEEDS),per_seed[i]))))
            for g,control in PAIRS:
                i, j = ORDER.index(g), ORDER.index(control)
                lo,hi = np.percentile(100*(1-draws[:,i]/draws[:,j]),[2.5,97.5])
                change = 100*(1-per_seed[i]/per_seed[j])
                comparisons.append(dict(checkpoint=tag, subset=name, group=g, control=control,
                                        rcf=avg[i], reference=avg[j], reduction_pct=100*(1-avg[i]/avg[j]),
                                        ci_low=lo, ci_high=hi, wins=int((change>0).sum()),
                                        **dict(zip(map(str,SEEDS),change))))
    write(root/'means.csv', means)
    write(root/'paired.csv', comparisons)
    for r in comparisons:
        if r['subset'] == 'all':
            print('{checkpoint} {group} vs {control} RCF {rcf:.7f} vs {reference:.7f}, reduction '
                  '{reduction_pct:+.3f}% [{ci_low:+.3f}, {ci_high:+.3f}], {wins}/3'.format(**r))
    plot(root, histories, comparisons)


def plot(root, histories, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)
    steps = [250,500,1000,1500,2000,2500]
    colors = ['#636b75', '#b86b2c', '#5755a6', '#00816f']
    labels = ['Original', 'Direct', 'Direct + two-hop', 'All three scales']
    for g,color,label in zip(ORDER,colors,labels):
        curves = np.array([[r['rcf'] for r in histories[g,s]] for s in SEEDS])
        axes[0].plot(steps,curves.mean(0),'o-',ms=4,color=color,label=label)
        axes[0].fill_between(steps,curves.min(0),curves.max(0),color=color,alpha=.09)
    axes[0].set(xticks=steps,xlabel='Standard PPO updates',ylabel='Validation RCF (lower is better)',
                title='Mean and range across three seeds')
    axes[0].legend(frameon=False, fontsize=9)
    for group, shift, color, label in zip(('full','local'),(-.14,.14),colors[:1:-1],labels[:1:-1]):
        rows = [r for r in comparisons if r['checkpoint']=='best' and r['control']=='standard'
                and r['group']==group and '_' not in r['subset']]
        center = np.array([r['reduction_pct'] for r in rows])
        bounds = np.array([[r['ci_low'],r['ci_high']] for r in rows]).T
        axes[1].errorbar(center,np.arange(len(rows))+shift,xerr=abs(bounds-center),fmt='o',
                         ms=4,capsize=3,color=color,label=label)
    axes[1].axvline(0,color='#888888',ls='--',lw=1)
    axes[1].set(yticks=range(len(rows)),yticklabels=[r['subset'].upper() for r in rows],
                xlabel='RCF reduction vs original encoder (%)',title='Test results and 95% graph intervals')
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    fig.savefig(root/'comparison.png',dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    analyze(p.parse_args().root)
