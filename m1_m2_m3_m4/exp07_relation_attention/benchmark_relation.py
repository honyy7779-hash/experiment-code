"""Evaluate paired policies on the new development set, including held-out scales."""
import argparse
import csv
from status import history
from pathlib import Path
import time

import numpy as np
import torch
from policy import SEEDS,GROUPS,load_actor,evaluate
from policy import SETS,read_dev,PREV


@torch.no_grad()
def benchmark(root,groups):
    torch.backends.cuda.matmul.allow_tf32 = False
    data = {(f,n):read_dev(f,n) for f,n in SETS}
    with (root/'scores.partial').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(('group','seed','checkpoint','update','id','family','N','rcf'))
        for g in groups:
            if g=='N0':
                old=PREV/'runs/main'
                if root.name=='extended':
                    old=old/'extended'
                with (old/'scores.csv').open() as f:
                    rows=[r for r in csv.reader(f) if r[0]=='N0']
                assert len(rows)==9600
                w.writerows(rows)
                continue
            for s in SEEDS:
                hist=history(root,g,s)
                cache={}
                for tag in ('best','last'):
                    actor,step=load_actor(root,g,s,tag)
                    assert step==(min(hist,key=lambda r:r['rcf']) if tag=='best' else hist[-1])['update']
                    if step not in cache:
                        start=time.monotonic()
                        result=[]
                        for (f,n),graphs in data.items():
                            scores=evaluate(actor,graphs)[:,0]
                            assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
                            result.extend((f'dev_{n}_{f}_{i}',f,n,v) for i,v in enumerate(scores))
                        assert len(result)==1600
                        cache[step]=result
                        print(g,s,tag,step,np.mean([r[-1] for r in result]),round(time.monotonic()-start,2),flush=True)
                    w.writerows((g,s,tag,step,*r) for r in cache[step])
                    file.flush()


    (root/'scores.partial').replace(root/'scores.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    a=p.parse_args()
    benchmark(a.root,a.groups)
