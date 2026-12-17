"""New development graphs. Reproduce the UV branch of prepare.py without writing to legacy data."""
from pathlib import Path
import hashlib
import json
import torch

from policy import POOL, HERE, peel
from core import generate

DEV = HERE/'runs/dev'
SETS = [(family,n) for family in ('er','ba') for n in (30,40,50,100,200)]


def read_dev(family,n,device='cuda'):
    return torch.load(DEV/f'{family}_{n}.pt',map_location=device,weights_only=True)


def batch(family,n,count,rng):
    raw,alive,meta = generate(count,n,kind=family,k=6.,generator=rng,metadata=True)
    xy = meta['xy']
    d = (xy[:,:,None]-xy[:,None]).square().sum(-1)
    upper = (alive[:,:,None]&alive[:,None]).triu(1)
    radius2 = d.masked_fill(~upper,torch.inf).flatten(1).sort(1).values[:,3*n-1,None,None]
    ctrl = (d<=radius2)&upper
    ctrl = ctrl|ctrl.mT
    w = torch.exp(-d/radius2)*ctrl
    edges = torch.stack((ctrl,raw[:,1].bool()),1)
    stable, live = peel(edges,alive)
    reach = stable | torch.eye(n,dtype=torch.bool,device=edges.device)
    for _ in range((n-1).bit_length()):
        x = reach.float()
        reach = (x@x)>0
    good = (live.sum(1)*5 >= 4*n) & reach.all(1).triu(1).any((1,2))
    assert (ctrl.sum((1,2))==6*n).all()
    return tuple(t[good].cpu() for t in (edges,alive,w))


def key(adj,alive):
    # Canonicalize padding so a training graph padded to 50 is also checked.
    a = adj[:,alive][:,:,alive].contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def existing():
    seen = set()
    for name in ('train_uv','val_uv',*(f'test_{n}_{f}' for f,n in SETS)):
        edges,alive,_ = torch.load(POOL/'data'/(name+'.pt'),map_location='cpu',weights_only=True)
        seen.update(key(a,v) for a,v in zip(edges,alive))
    return seen


if __name__=='__main__':
    torch.set_num_threads(1)
    seen = existing()
    DEV.mkdir(parents=True, exist_ok=False)
    with (DEV/'graphs.jsonl').open('x') as out:
        for j,(f,n) in enumerate(SETS):
            seed = 606100+j
            rng = torch.Generator(device='cuda').manual_seed(seed)
            need = 200 if n<=50 else 100
            blocks = []
            while need:
                z = batch(f,n,need+8,rng)
                blocks.append(tuple(t[:need] for t in z))
                need -= len(blocks[-1][0])
            data = tuple(torch.cat(ts) for ts in zip(*blocks))
            for i,(a,v) in enumerate(zip(*data[:2])):
                h = key(a,v)
                assert h not in seen
                seen.add(h)
                print(json.dumps(dict(id=f'dev_{n}_{f}_{i}',seed=seed,sha256=h)),file=out)
            torch.save(data,DEV/f'{f}_{n}.pt')
            print(f,n,len(data[0]),flush=True)
