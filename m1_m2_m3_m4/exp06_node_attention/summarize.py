"""Summaries stratified by training seed. Each independent policy gets equal weight."""
import argparse
from pathlib import Path
import numpy as np
from analyze import rows
from policy import GROUPS, SEEDS
from diagnostics import write


def summarize(root):
    def read(table):
        return rows(root/(table+'.csv'))
    tables={t:read(t) for t in ['gates','timing','training','fixed_gate','small','limited','frozen']}
    def subset(table,g,**kwargs):
        return [r for r in tables[table] if r['group']==g and all(r[k]==str(v) for k,v in kwargs.items())]
    def mean(z,key):
        return np.mean([float(r[key]) for r in z])
    def total(z,key):
        return sum(int(r[key]) for r in z)
    result=[]
    for g in GROUPS:
        gates=subset('gates',g,stage=0,step=3)
        small=[r for r in subset('small',g) if r['kind']!='ring']
        pert=subset('small',g,kind='permuted')
        probe=subset('fixed_gate',g)
        train=subset('training',g)
        frozen=subset('frozen',g)
        result.append(dict(group=g,params=train[0]['params'],seconds=mean(train,'seconds'),
                           peak_MiB=max(int(r['peak_MiB']) for r in train),
                           episodes=total(train,'episodes'),transitions=total(train,'transitions'),
                           **{f'ms_{n}':mean(subset('timing',g,N=n),'ms') for n in [50,100,200]},
                           **{k:mean(gates,k) for k in ['mean','p01','p99','within_sd','channel_sd','outside_pct']},
                           first_change=total(probe,'first'),changes=total(probe,'changed'),
                           decisions=total(probe,'decisions'),change_pct=100*total(probe,'changed')/total(probe,'decisions'),
                           half_pct=100*(mean(probe,'half_rcf')/mean(probe,'rcf')-1),
                           exact_hit_pct=100*mean(small,'hit'),regret=mean(small,'regret'),
                           top_change_pct=100*mean(pert,'changed'),gap_3=mean(subset('limited',g),'gap_3'),
                           frozen_hit_pct=100*mean(frozen,'hit'),frozen_regret=mean(frozen,'regret')))
    write(root/'summary.csv',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    summarize(p.parse_args().root)
