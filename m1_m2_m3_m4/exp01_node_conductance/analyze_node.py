"""Paired RCF comparisons and seed-level sensitivity on matched communication graphs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from benchmark_node import OLD, SETS, SEEDS


def write(file,rows):
    with file.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(root):
    histories={}
    training=[]
    for group in ('E','node'):
        for seed in SEEDS:
            p=(OLD if group=='E' else root)/group/str(seed)
            h=list(map(json.loads,(p/'train.jsonl').read_text().splitlines()))
            assert [r['update'] for r in h]==[250,500,1000,1500,2000,2500]
            histories[group,seed]=h
            best=min(h,key=lambda r:r['rcf'])
            training.append(dict(group=group,seed=seed,best_step=best['update'],best_val=best['rcf'],
                                 last_val=h[-1]['rcf'],**{k:h[-1][k] for k in ('episodes','transitions','seconds','peak_MiB')}))
    write(root/'training.csv',training)
    scores={}
    with (root/'scores.csv').open() as f:
        for r in csv.DictReader(f):
            group,seed,tag=r['group'],int(r['seed']),r['checkpoint']
            h=histories['node' if group=='disabled' else group,seed]
            assert int(r['update'])==(min(h,key=lambda z:z['rcf'])['update'] if tag=='best' else 2500)
            key=r['family'],int(r['N']),r['id']
            table=scores.setdefault((group,tag,seed),{})
            assert key not in table
            table[key]=float(r['rcf'])
    idx=sorted((f,n,f'test_{n}_{f}_{i}') for f,n in SETS for i in range(200 if n<=50 else 100))
    assert len(scores)==15 and all(sorted(t)==idx for t in scores.values())
    fam=np.array([i[0] for i in idx])
    size=np.array([i[1] for i in idx])
    masks={'all':np.ones(len(idx),bool),'er':fam=='er','ba':fam=='ba'}
    masks.update({str(n):size==n for n in np.unique(size)})
    masks.update({f'{f}_{n}':(fam==f)&(size==n) for f,n in SETS})
    rng=np.random.default_rng(42319)
    weights=np.zeros((4000,len(idx)))
    for f,n in sorted(SETS):
        mask=masks[f'{f}_{n}']
        m=mask.sum()
        weights[:,mask]=rng.multinomial(m,np.ones(m)/m,size=len(weights))
    means,compare=[],[]
    for tag in ('best','last'):
        groups=['node','E']+(['disabled'] if tag=='best' else [])
        z=np.array([[[scores[g,tag,s][i] for i in idx] for s in SEEDS] for g in groups])
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
        for name,mask in masks.items():
            per_seed=z[:,:,mask].mean(2)
            avg=per_seed.mean(1)
            draws=weights[:,mask]@z[:,:,mask].mean(1).T
            for i,g in enumerate(groups):
                means.append(dict(checkpoint=tag,subset=name,group=g,graphs=int(mask.sum()),
                                  rcf=avg[i],**dict(zip(map(str,SEEDS),per_seed[i]))))
                if i==0:
                    continue
                lo,hi=np.percentile(100*(1-draws[:,0]/draws[:,i]),[2.5,97.5])
                change=100*(1-per_seed[0]/per_seed[i])
                compare.append(dict(checkpoint=tag,subset=name,control=g,node=avg[0],reference=avg[i],
                                    reduction_pct=100*(1-avg[0]/avg[i]),ci_low=lo,ci_high=hi,wins=int((change>0).sum()),
                                    **dict(zip(map(str,SEEDS),change))))
    write(root/'means.csv',means)
    write(root/'paired.csv',compare)
    for r in compare:
        if r['subset']=='all':
            print('{checkpoint} vs {control} RCF {node:.7f} vs {reference:.7f}, reduction '
                  '{reduction_pct:+.3f}% [{ci_low:+.3f}, {ci_high:+.3f}], {wins}/3'.format(**r))
    plot(root,histories,compare)


def plot(root,histories,compare):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),constrained_layout=True)
    steps=[250,500,1000,1500,2000,2500]
    for g,color,label in [('E','#514774','Topology (E)'),('node','#007c70','Topology + conductance')]:
        curves=np.array([[r['rcf'] for r in histories[g,s]] for s in SEEDS])
        axes[0].plot(steps,curves.mean(0),'o-',ms=4,color=color,label=label)
        axes[0].fill_between(steps,curves.min(0),curves.max(0),color=color,alpha=.10)
    axes[0].set(xticks=steps,xlabel='PPO updates',ylabel='Validation RCF (lower is better)',
                title='Mean and range across three seeds')
    axes[0].legend(frameon=False)
    rows=[r for r in compare if r['checkpoint']=='best' and r['control']=='E' and '_' not in r['subset']]
    for i,r in enumerate(rows):
        val=r['reduction_pct']
        axes[1].errorbar(val,i,xerr=[[val-r['ci_low']],[r['ci_high']-val]],fmt='o',capsize=3,
                         color='#007c70' if val>0 else '#ae5932')
    axes[1].axvline(0,color='#888888',ls='--',lw=1)
    axes[1].set(yticks=range(len(rows)),yticklabels=[r['subset'].upper() for r in rows],
                xlabel='RCF reduction vs E (%)',title='Test results and 95% graph intervals')
    axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    fig.savefig(root/'comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    analyze(p.parse_args().root)
