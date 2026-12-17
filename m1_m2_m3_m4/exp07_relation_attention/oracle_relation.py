"""Exact first-action regret, isolated layer relabeling and short lookahead."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from policy import ROOT, GROUPS, SEEDS, Communication, load_actor
from check import ref
from diagnostics import write
from policy import read_dev, Predict


def exact(w):
    """Memoized search on a bit mask of surviving devices, after mandatory peeling."""
    n = len(w[0])
    ids = np.arange(n)
    bits = 1 << ids
    @lru_cache(None)
    def settle(mask):
        live = mask & bits > 0
        while True:
            keep = live & (w[:,:,live]>0).any(2).all(0)
            if np.array_equal(keep,live):
                return int(bits[live].sum())
            live = keep

    @lru_cache(None)
    def conduct(mask):
        keep = (mask & bits)>0
        return np.stack([ref(a*keep[:,None]*keep[None,:]) for a in w])

    start = settle((1<<n)-1)
    c = conduct(start)
    scale = c.sum((1,2))/np.maximum(1,(c>0).sum((1,2)))
    if not scale.min()>0:
        return None

    @lru_cache(None)
    def total(mask):
        x,y = conduct(mask)/scale[:,None,None]
        return np.divide(x*y,x+y,out=np.zeros_like(x),where=x+y>0).sum()

    initial = total(start)
    if initial<=0:
        return None
    divisor = initial*bin(start).count('1')

    @lru_cache(None)
    def tail(mask):
        now = total(mask)/divisor
        if now==0:
            return 0.
        return now+min(tail(settle(mask^(1<<i))) for i in range(n) if mask & (1<<i))

    return np.array([tail(settle(start^(1<<i))) if start & (1<<i) else np.inf
                     for i in range(n)])


def cycles(order):
    w=np.zeros((2,6,6))
    for layer,seq in enumerate(('012345',order)):
        for a,b in zip(seq,seq[1:]+seq[:1]):
            w[layer,int(a),int(b)]=w[layer,int(b),int(a)]=(.7,1.)[layer]
    return w


def cases():
    for seq in ('012435','013524','021435','013245'):
        w=cycles(seq)
        yield 'ring',seq,w,exact(w)
    rng=np.random.default_rng(61141)
    for n in (6,7,8):
        made=0
        while made<32:
            xy=rng.random((n,2))
            d=((xy[:,None]-xy[None,:])**2).sum(-1)
            r2=np.sort(d[np.triu_indices(n,1)])[round(1.5*n)-1]
            c=np.exp(-d/r2)*(d<=r2)
            np.fill_diagonal(c,0.)
            data=np.triu(rng.random((n,n))<3/(n-1),1)
            d=(data|data.T).astype(float)
            if min(c.sum(1).min(),d.sum(1).min())<=0:
                continue
            perm=rng.permutation(n)
            w=np.stack((c,d))
            changed=np.stack((c,d[np.ix_(perm,perm)]))
            if np.array_equal(w,changed):
                continue
            q,u=exact(w),exact(changed)
            if q is None or u is None or np.max(abs(q-u))<1e-5:
                continue
            if np.array_equal(q<=q.min()+1e-10,u<=u.min()+1e-10):
                continue
            key=f'{n}_{made}'
            yield 'small',key,w,q
            yield 'permuted',key,changed,u
            made+=1


def tensors(weights):
    w=torch.tensor(np.array(weights))
    return (w>0,torch.ones(len(w),w.shape[-1],dtype=torch.bool),w[:,0])


def tied_metrics(logits,q):
    chosen=(logits.max(1,keepdims=True)-logits)<=1e-6
    best=q.min(1,keepdims=True)
    prob=chosen/chosen.sum(1,keepdims=True)
    return chosen,(prob*(q<=best+1e-10)).sum(1),(prob*(q-best)).sum(1)


@torch.no_grad()
def small(root,groups):
    torch.set_num_threads(1)
    examples=list(cases())
    answers=[]
    for kind,key,w,q in examples:
        for i,v in enumerate(q):
            answers.append(dict(kind=kind,case=key,N=len(q),node=i,rcf_given_first=v))
    write(root/'exact.csv',answers)
    rows=[]
    ring_rows=[]
    for g in groups:
        for seed in SEEDS:
            actor,_=load_actor(root,g,seed,device='cpu')
            for n in (6,7,8):
                subset=[e for e in examples if len(e[3])==n]
                env=Communication(*tensors([e[2] for e in subset]))
                logits=Predict(actor,device="cpu")(env.edges,env.info()).numpy()
                assert np.isfinite(logits).all()
                q=np.stack([e[3] for e in subset])
                tied,hit,gap=tied_metrics(logits,q)
                for i,(kind,key,_,_) in enumerate(subset):
                    if kind=='ring':
                        for j,logit in enumerate(logits[i]):
                            ring_rows.append(dict(group=g,seed=seed,case=key,node=j,
                                                  logit=logit,top=int(tied[i,j]),rcf_given_first=q[i,j]))
                    change=kind=='permuted'
                    rows.append(dict(group=g,seed=seed,kind=kind,case=key,N=n,
                                     ties=int(tied[i].sum()),hit=hit[i],regret=gap[i],
                                     changed=int(not np.array_equal(tied[i],tied[i-1])) if change else '',
                                     score_change=abs(logits[i]-logits[i-1]).mean() if change else ''))
    write(root/'small.csv',rows)
    write(root/'rings.csv',ring_rows)
    for g in groups:
        z=[r for r in rows if r['group']==g and r['kind']!='ring']
        print(g,np.mean([r['hit'] for r in z]),np.mean([r['regret'] for r in z]),
              np.mean([r['changed'] for r in z if r['kind']=='permuted']))


@torch.no_grad()
def limited(root,groups):
    """Force every legal first move, then use the same N0 policy for two more moves."""
    torch.backends.cuda.matmul.allow_tf32=False
    common,_=load_actor(root,'N0',SEEDS[0])
    models={(g,s):load_actor(root,g,s)[0] for g in groups for s in SEEDS}
    rows=[]
    for n in (30,50,100,200):
        for f in ('er','ba'):
            graphs=tuple(x[:12] for x in read_dev(f,n))
            env=Communication(*graphs)
            idx,moves=env.alive.nonzero(as_tuple=True)
            scores=torch.full(env.alive.shape,torch.inf,dtype=torch.double,device='cuda')
            for batch,first in zip(idx.split(128),moves.split(128)):
                sim=Communication(*(x[batch] for x in graphs))
                cost=-sim.step(first)
                for _ in range(2):
                    cost-=sim.step(common(sim.edges,sim.info()).argmax(1))
                scores[batch,first]=cost
            for (g,s),actor in models.items():
                logits=Predict(actor)(env.edges,env.info())
                tied=(logits.amax(1,keepdim=True)-logits)<=1e-6
                gap=scores-scores.amin(1,keepdim=True)
                regret=gap.masked_fill(~tied,0).sum(1)/tied.sum(1)
                assert torch.isfinite(regret).all()
                for i,v in enumerate(regret.tolist()):
                    rows.append(dict(group=g,seed=s,id=f'dev_{n}_{f}_{i}',N=n,family=f,gap_3=v))
    write(root/'limited.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    p.add_argument('--small-only',action='store_true')
    a=p.parse_args()
    small(a.root,a.groups)
    if not a.small_only:
        limited(a.root,a.groups)
