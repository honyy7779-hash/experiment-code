"""Grouped cross-validation of a linear readout from frozen final node vectors."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from policy import SEEDS,GROUPS,load_actor,Communication
from oracle import cases,tensors,tied_metrics
from diagnostics import write


@torch.no_grad()
def representation(actor,env):
    # Read h after the last projection. Reapply the actual real-node gate only.
    captured=[]
    hook=actor.project.register_forward_hook(lambda module,inputs,out: captured.append(out))
    try:
        actor(env.edges,env.info())
    finally:
        hook.remove()
    b,_,n,_=env.edges.shape
    h=captured[0].tanh().view(b,2,n+1,32)[:,:,:n]
    z=F.normalize(h+actor.gate(h)*h.flip(1),dim=-1)
    return z.transpose(1,2).flatten(2).double().numpy()


def run(root,groups):
    torch.set_num_threads(1)
    examples=[r for r in cases() if r[0]!='ring']
    batches=[]
    for n in (6,7,8):
        ex=[r for r in examples if len(r[3])==n]
        env=Communication(*tensors([r[2] for r in ex]))
        folds=np.array([int(r[1].split('_')[1])%4 for r in ex])
        q=np.stack([r[3] for r in ex])
        batches.append((env,folds,q))
    rows=[]
    for g in groups:
        for s in SEEDS:
            actor,_=load_actor(root,g,s,device='cpu')
            data=[]
            for env,folds,q in batches:
                z=representation(actor,env)
                data.append((z-z.mean(1,keepdims=True),folds,q))
            for k in range(4):
                # Paired graphs always stay in the same fold. Standardize on train only.
                x=np.concatenate([z[f!=k].reshape(-1,64) for z,f,q in data])
                y=np.concatenate([(q.mean(1,keepdims=True)-q)[f!=k].ravel() for z,f,q in data])
                sd=np.maximum(x.std(0),1e-8)
                x=x/sd
                w=np.linalg.solve(x.T@x+np.eye(64),x.T@y)
                for z,f,q in data:
                    est=(z[f==k]/sd)@w
                    _,hit,gap=tied_metrics(est,q[f==k])
                    rows.append(dict(group=g,seed=s,fold=k,N=q.shape[1],graphs=len(gap),
                                     hit=hit.mean(),regret=gap.mean()))
    write(root/'frozen.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    a=p.parse_args()
    run(a.root,a.groups)
