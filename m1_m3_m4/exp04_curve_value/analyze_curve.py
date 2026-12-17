"""Paired comparisons. Positive reductions indicate smaller RCF."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from curve_policy import SEEDS
FIELDS = ("E","direct","monotone")
from score_curve import SETS, folder

PAIRS=[('direct','E'),('monotone','E'),('monotone','direct')]


def write(file,rows):
    with file.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(root):
    curves={}
    training=[]
    best_steps={}
    for group in FIELDS:
        curves[group]=[]
        for seed in SEEDS:
            path=folder(root,group,seed)
            hist=list(map(json.loads,(path/'train.jsonl').read_text().splitlines()))
            steps=[r['update'] for r in hist]
            assert steps==[250,500,1000,1500,2000,2500]
            best=min(hist,key=lambda r:r['rcf'])
            best_steps[group,seed]=best['update']
            curves[group].append([r['rcf'] for r in hist])
            training.append(dict(group=group,seed=seed,best_step=best['update'],best_val=best['rcf'],
                                 last_val=hist[-1]['rcf'],**{k:hist[-1][k] for k in
                                 ('episodes','transitions','seconds','peak_MiB')}))
    write(root/'training.csv',training)
    scores={}
    with (root/'scores.csv').open() as stream:
        for r in csv.DictReader(stream):
            group,tag,seed=r['group'],r['checkpoint'],int(r['seed'])
            assert int(r['update'])==(2500 if tag=='last' else best_steps[group,seed])
            d=scores.setdefault((group,tag,seed),{})
            idx=r['family'],int(r['N']),r['id']
            assert idx not in d
            d[idx]=float(r['rcf'])
    graphs=sorted((f,n,f'test_{n}_{f}_{j}') for f,n in SETS for j in range(200 if n<=50 else 100))
    assert len(scores)==18 and len(graphs)==1600
    assert all(sorted(d)==graphs for d in scores.values())
    families=np.array([g[0] for g in graphs])
    sizes=np.array([g[1] for g in graphs])
    masks={'all':np.ones(len(graphs),bool),'er':families=='er','ba':families=='ba'}
    masks.update({str(n):sizes==n for n in np.unique(sizes)})
    masks.update({f'{f}_{n}':(families==f)&(sizes==n) for f,n in SETS})
    rng=np.random.default_rng(42319)
    weights=np.zeros((4000,len(graphs)))
    for f,n in sorted(SETS):
        mask=masks[f'{f}_{n}']
        m=int(mask.sum())
        weights[:,mask]=rng.multinomial(m,np.ones(m)/m,size=len(weights))
    means,paired=[],[]
    for tag in ('best','last'):
        groups=list(FIELDS)
        z=np.array([[[scores[g,tag,s][i] for i in graphs] for s in SEEDS] for g in groups])
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
        for name,mask in masks.items():
            by_seed=z[:,:,mask].mean(2)
            by_graph=z[:,:,mask].mean(1)
            avg=by_seed.mean(1)
            draws=weights[:,mask]@by_graph.T
            for k,g in enumerate(groups):
                means.append(dict(checkpoint=tag,subset=name,group=g,graphs=int(mask.sum()),rcf=avg[k],
                                  **dict(zip(map(str,SEEDS),by_seed[k]))))
            for group,control in PAIRS:
                i,j=groups.index(group),groups.index(control)
                lo,hi=np.percentile(100*(1-draws[:,i]/draws[:,j]),[2.5,97.5])
                gain=100*(1-by_seed[i]/by_seed[j])
                loo=100*(1-(by_seed[i].sum()-by_seed[i])/(by_seed[j].sum()-by_seed[j]))
                paired.append(dict(checkpoint=tag,subset=name,group=group,control=control,rcf=avg[i],
                                   reference=avg[j],reduction_pct=100*(1-avg[i]/avg[j]),ci_low=lo,
                                   ci_high=hi,wins=int((gain>0).sum()),leave_one_min=loo.min(),
                                   leave_one_max=loo.max(),**dict(zip(map(str,SEEDS),gain))))
    write(root/'means.csv',means)
    write(root/'paired.csv',paired)
    for r in paired:
        if r['subset']=='all':
            print('{checkpoint} {group} vs {control} RCF {rcf:.7f} vs {reference:.7f}, reduction '
                  '{reduction_pct:+.3f}% [{ci_low:+.3f},{ci_high:+.3f}] wins {wins}/3'.format(**r))
    # Figures combine these results with the independent forecasts.


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,default=Path('runs/main'))
    run(parser.parse_args().root)
