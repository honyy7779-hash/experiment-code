"""Paired stratified graph intervals for frozen models. Training seeds are not resampled."""
import csv, argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
root=p.parse_args().root
with (root/'development.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==9600
for budget in ['2500','5000']:
    groups={}
    for row in rows:
        if row['budget']!=budget:
            continue
        key=(row['family'],int(row['N']),row['id'])
        d=groups.setdefault(key,{})
        assert row['seed'] not in d
        d[row['seed']]=[float(row[k]) for k in ['base','favor_control']]
    assert len(groups)==1600 and all(sorted(d)==['2026','2027','2028'] for d in groups.values())
    rng=np.random.default_rng(6126)
    blocks={}
    for f,n in sorted({k[:2] for k in groups}):
        x=np.array([np.mean(list(d.values()),axis=0) for k,d in groups.items() if k[:2]==(f,n)])
        assert len(x)==(200 if n<=50 else 100)
        weights=rng.multinomial(len(x),np.ones(len(x))/len(x),size=4000)
        blocks[f,n]=(x,weights@x)
    for key in ['all','er','ba','small','large']:
        items=[v for (f,n),v in blocks.items() if key in ('all',f,'small' if n<=50 else 'large')]
        x=np.concatenate([v[0] for v in items])
        a,b=x.mean(0)
        u,v=sum(z[1] for z in items).T
        print(budget,key,'n',len(x),'base',a,'probe',b,'gain%',100*(1-b/a),'CI',np.percentile(100*(1-v/u),[2.5,97.5]),'wins',sum(x[:,1]<x[:,0]))
