"""Gate measurements on shared states, inference timing and finite-horizon checks."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from policy import GROUPS, SEEDS, load_actor, Communication, read
from development import read_dev


def write(path, rows):
    with path.open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def gate_rows(actor, edges, info, group, seed, stage):
    actor.trace = {}
    z = actor(edges,info)
    trace = actor.trace
    actor.trace = None
    torch.testing.assert_close(z,actor(edges,info),atol=5e-5,rtol=1e-5)
    live = edges.any(-1)
    for step,g in trace.items():
        m = live.sum(2,keepdim=True).clamp_min(1)
        mu = (g*live[...,None]).sum(2)/m
        var = ((g-mu[:,:,None]).square()*live[...,None]).sum(2)/m
        entries = g[live].float().cpu().numpy()
        vals = np.quantile(entries,[0,.01,.5,.99,1])
        yield dict(group=group,seed=seed,stage=stage,step=step,channels=g.size(-1),
                   count=len(entries),mean=entries.mean(),std=entries.std(),
                   within_sd=float(var.sqrt().mean()),channel_sd=float(g[live].std(-1,unbiased=False).mean()),
                   outside_pct=100*((entries<1/(1+np.e))|(entries>1/(1+np.exp(-1)))).mean(),
                   **dict(zip(('min','p01','median','p99','max'),vals)))


def common_states():
    env = Communication(*read('val_uv'))
    states = []
    rng = torch.Generator(device='cuda').manual_seed(651)
    for t in range(11):
        if t in (0,5,10):
            good = env.f>0
            states.append((env.edges[good],env.info()[good],t))
        if t<10:
            priority = torch.rand(env.alive.shape,generator=rng,device='cuda')
            env.step(priority.masked_fill(~env.alive,-1).argmax(1))
    return states


def time_actor(actor, group, seed, batches):
    for n,(e,info) in batches.items():
        times = []
        for i in range(len(e)):
            x,y = e[i:i+1],info[i:i+1]
            actor(x,y)
            trial = []
            for _ in range(5):
                start = perf_counter()
                actor(x,y).argmax(1)
                trial.append((perf_counter()-start)*1000)
            times.append(np.median(trial))
        yield dict(group=group,seed=seed,N=n,graphs=len(e),ms=np.median(times))


def cpu_batches():
    batches = {}
    for n in (50,100,200):
        graphs = tuple(torch.cat([a[:10] for a in ts]) for ts in zip(*(read_dev(f,n,'cpu') for f in ('er','ba'))))
        env = Communication(*graphs)
        batches[n] = env.edges,env.info()
    return batches


@torch.no_grad()
def run(root,groups):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    states = common_states()
    batches = cpu_batches()
    gates, costs = [],[]
    for group in groups:
        for seed in SEEDS:
            actor,_ = load_actor(root,group,seed)
            for edges,info,t in states:
                gates.extend(gate_rows(actor,edges,info,group,seed,t))
            costs.extend(time_actor(actor.cpu(),group,seed,batches))
    write(root/'gates.csv',gates)
    write(root/'timing.csv',costs)
    for group in groups:
        rows = [r for r in gates if r['group']==group and r['step']==3 and r['stage']==0]
        print(group,{k:round(np.mean([r[k] for r in rows]),6) for k in
                     ('mean','within_sd','channel_sd','p01','p99','outside_pct')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    a=p.parse_args()
    run(a.root,a.groups)
