"""Paired analysis on the 10 common graph strata, averaging seed replicas first."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

METRICS = ('structure','rcf','joint','audc')
SEEDS = [2026,2027,2028]


def write(file, rows):
    with file.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(root):
    scores = {}
    with (root/'scores.csv').open() as file:
        for row in csv.DictReader(file):
            key = row['group'],row['checkpoint'],int(row['seed'])
            table = scores.setdefault(key,{})
            idx = row['family'],int(row['N']),row['id']
            assert idx not in table
            table[idx]=[float(row[k]) for k in METRICS]
    graphs = sorted(next(iter(scores.values())))
    assert len(scores)==16 and len(graphs)==1600
    assert all(sorted(d)==graphs for d in scores.values())
    families=np.array([g[0] for g in graphs])
    sizes=np.array([g[1] for g in graphs])
    strata = sorted(set(zip(families,sizes)))
    assert len(strata)==10
    masks={'all':np.ones(1600,dtype=bool), 'er':families=='er', 'ba':families=='ba'}
    masks.update({str(n):sizes==n for n in np.unique(sizes)})
    masks.update({f'{f}_{n}':(families==f)&(sizes==n) for f,n in strata})
    means, seed_scores, comparisons, training = [],[],[],[]
    for group in ('standard','asymmetric'):
        for s in SEEDS:
            with (root/group/str(s)/'train.jsonl').open() as f:
                history=list(map(json.loads,f))
            best=min(history,key=lambda r:r['joint'])
            end=history[-1]
            training.append(dict(group=group,seed=s,best_step=best['update'],best_val_joint=best['joint'],
                                 **{k:end[k] for k in ('update','episodes','transitions','seconds','peak_MiB')}))
    series={}
    for group,label in sorted(set(k[:2] for k in scores)):
        seeds=[2026] if group=='original' else SEEDS
        a=np.array([[scores[group,label,s][i] for i in graphs] for s in seeds])
        assert np.isfinite(a).all() and (a>=0).all()
        np.testing.assert_allclose(a[:,:,2],a[:,:,:2].mean(2),rtol=1e-10)
        series[group,label]=a
        for name,mask in masks.items():
            by_seed=a[:,mask].mean(1)
            means.append(dict(group=group,checkpoint=label,subset=name,graphs=int(mask.sum()),
                              seeds=len(seeds),**dict(zip(METRICS,by_seed.mean(0)))))
            for s,z in zip(seeds,by_seed):
                seed_scores.append(dict(group=group,checkpoint=label,subset=name,seed=s,
                                        **dict(zip(METRICS,z))))
    rng=np.random.default_rng(42319)
    # Bootstrap graph IDs within each family and size. Multinomial counts
    # implement paired draws without replicating the complete score tensor.
    weights=np.zeros((4000,len(graphs)),dtype=np.float64)
    for f,n in strata:
        mask=masks[f'{f}_{n}']
        count=int(mask.sum())
        assert count==(200 if n<=50 else 100)
        weights[:,mask]=rng.multinomial(count,np.ones(count)/count,size=len(weights))
    for label,control in [('best','standard'),('last','standard'),('best','transfer'),('best','original')]:
        test,base=series['asymmetric',label],series[control,label]
        for name,mask in masks.items():
            x,y=test[:,mask,:],base[:,mask,:]
            a,b=x.mean((0,1)),y.mean((0,1))
            # Reuse identical resampling weights for both policies and all metrics.
            draws=weights[:,mask] @ np.column_stack([x.mean(0),y.mean(0)])
            lo,hi=np.percentile(100*(draws[:,:4]/draws[:,4:]-1),[2.5,97.5],axis=0)
            diff=100*(x.mean(1)/y.mean(1)-1)
            for j,m in enumerate(METRICS):
                comparisons.append(dict(checkpoint=label,control=control,subset=name,metric=m,
                                        asymmetric=a[j],reference=b[j],change_pct=100*(a[j]/b[j]-1),
                                        ci_low=lo[j],ci_high=hi[j],wins=int(sum(diff[:,j]<0)),
                                        **{str(s):v for s,v in zip(SEEDS,diff[:,j])}))
    write(root/'means.csv',means)
    write(root/'paired.csv',comparisons)
    write(root/'seeds.csv',seed_scores)
    write(root/'training.csv',training)
    for r in comparisons:
        if r['subset']=='all':
            print('{checkpoint:4} {control:9} {metric:9} {asymmetric:.6f} {reference:.6f} '
                  '{change_pct:+.2f}% [{ci_low:+.2f}, {ci_high:+.2f}]'.format(**r))


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    ax=axes[0]
    for group,color,label in [('standard','#505888','Standard PPO'),('asymmetric','#00786e','Asymmetric PPO')]:
        rows=[list(map(json.loads,(root/group/str(s)/'train.jsonl').read_text().splitlines())) for s in SEEDS]
        x=[r['update'] for r in rows[0]]
        ys=np.array([[r['joint'] for r in h] for h in rows])
        ax.plot(x,ys.mean(0),'o-',markersize=4,color=color,label=label)
        ax.fill_between(x,ys.min(0),ys.max(0),color=color,alpha=.15)
    ax.set(xlabel='Optimizer updates',ylabel='Validation joint area',xticks=x,title='Mean and range across three seeds')
    ax.legend(frameon=False)
    with (root/'paired.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['checkpoint']=='best' and r['control']=='standard'
              and r['metric']=='joint' and r['subset'] in ['all','er','ba','30','40','50','100','200']]
    ax=axes[1]
    for j,r in enumerate(rows):
        y=float(r['change_pct'])
        lo,hi=float(r['ci_low']),float(r['ci_high'])
        ax.errorbar(y,j,xerr=[[y-lo],[hi-y]],fmt='o',capsize=3,color='#00786e' if y<0 else '#9b4a22')
    ax.axvline(0,ls='--',lw=1,c='#7b8288')
    ax.set(yticks=range(len(rows)),yticklabels=[r['subset'].upper() for r in rows],
           xlabel='Change in joint area (%)',title='Asymmetric vs standard PPO, 95% graph CI')
    ax.invert_yaxis()
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    fig.savefig(root/'comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    root=p.parse_args().root
    analyze(root)
    plot(root)
