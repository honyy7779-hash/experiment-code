"""Coverage and fixed-weight interventions. No access to training or development scores."""
import csv
import argparse
import time
import numpy as np
import torch
from policy import (SEEDS, GROUPS, STRUCT, SHUFFLE, Predict, load_actor, read, read_dev,
                    Communication, evaluate, permutation, pack, HERE)
from m2.exp07_relation_attention.relation import types
from test_relation import validate

DRAWS=(73001,73002,73003)


def write(path,rows):
    with path.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def common_states():
    env=Communication(*read('val_uv'))
    rng=torch.Generator(device='cuda').manual_seed(651)
    for t in range(11):
        if t in (0,5,10):
            active=env.f>0
            yield env.edges[active],env.info()[active],t
        if t<10:
            z=torch.rand(env.alive.shape,generator=rng,device='cuda')
            env.step(z.masked_fill(~env.alive,-1).argmax(1))


def coverage(edges,seed,stage,actor,info):
    """Index coverage, changes in paired features and changes in pooled messages."""
    t=types(edges)
    live=(t>0).any(-1)
    device=edges.device
    ids=torch.arange(t.size(-1),device=device).expand_as(t)
    actor.trace={}
    projected=[]
    hook=actor.sender.register_forward_hook(lambda m,args,x: projected.append(x.tanh()))
    actor.mode=None
    actor(edges,info)
    hook.remove()
    data=projected[0][:,1]
    actor.mode='R3.1'
    actor(edges,info,pack(edges,ids.int()))
    base=actor.trace['delta']
    for draw in DRAWS:
        rng=torch.Generator(device=device).manual_seed(draw)
        p=permutation(edges,'R3.1',rng)
        validate(edges,'R3.1',p)
        actor(edges,info,pack(edges,p))
        effect=(actor.trace['delta']-base).abs().amax((1,3))>1e-6
        move=p!=ids
        # A projected target can actually be observed on data edges only.
        b,n,w=data.shape
        new=data.gather(1,p.long().view(b,-1,1).expand(-1,-1,w)).view(b,n,n,w)
        diff=(new-data[:,None]).abs().amax(-1)>1e-6
        visible=move & edges[:,1] & diff
        paired=visible & edges[:,0]
        eligible=(t==3).sum(-1)>=2
        assert not (effect & ~eligible).any()
        for key,mask in [('any',t>0),('11',t==3),('10',t==2),('01',t==1)]:
            count=mask.sum(2)
            moved=(mask&move).any(-1)
            total=int(live.sum())
            yield dict(seed=seed,stage=stage,draw=draw,kind=key,graphs=len(edges),
                       nodes=total,zero=int(((count==0)&live).sum()),one=int((count==1).sum()),
                       eligible=int(moved.sum()),insufficient=int((live&~moved).sum()),
                       eligible_pct=100*int(moved.sum())/total,
                       records=int(mask.sum()),moved_records=int((mask&move).sum()),
                       visible_changed=int((mask&visible).any(2).sum()),
                       paired_changed=int((mask&paired).any(2).sum()),
                       message_changed=int(effect.sum()) if key in ('any','11') else 0)
    actor.trace=None
    actor.mode=None


def intervention(actor,graphs,group,seed,mode,draw):
    """Score every active decision on the reference path; also run altered policies freely."""
    env=Communication(*graphs)
    device=env.edges.device
    rng=torch.Generator(device=device).manual_seed(draw)
    base=torch.zeros_like(env.f)
    totals=torch.zeros(10,dtype=torch.float64,device=device)
    for t in range(env.edges.size(-1)):
        active=env.f>0
        if not active.any():
            break
        e,info=env.edges,env.info()
        actor.mode=None
        actor.disabled=False
        logits=actor(e,info)
        if mode in SHUFFLE:
            p=permutation(e,mode,rng)
            actor.mode=mode
            alt=actor(e,info,pack(e,p))
            if mode=='R3.1':
                # Enforce the mathematical no-op on receivers with <2 shared
                # edges, excluding floating-point reassociation from the probe.
                eligible=(e[:,0]&e[:,1]).sum(-1)>=2
                alt=torch.where(eligible,alt,logits)
        else:
            actor.disabled=True
            alt=actor(e,info)
        action=logits.argmax(1)
        changed=(action!=alt.argmax(1))&active
        if t==0:
            first=int(changed.sum())
        delta=(logits-alt).abs().masked_fill(~env.alive,0)
        effective=(delta.amax(1)>1e-6)&active
        m=env.alive.sum(1).clamp_min(1)
        eligible=(e[:,0]&e[:,1]).sum(-1)>=2
        covered=eligible.any(1)&active
        top=eligible.gather(1,action[:,None]).flatten()&active
        totals+=torch.stack((active.sum(),changed.sum(),effective.sum(),
                             (active*delta.sum(1)/m).sum(),(changed&effective).sum(),
                             ((delta>1e-6)&active[:,None]).sum(),(active*m).sum(),(eligible&active[:,None]).sum(),covered.sum(),top.sum()))
        base-=env.step(action)
    assert (env.f==0).all() and torch.isfinite(base).all()
    if mode=='R3.1':
        # Use the same corrected logits for independent trajectories.
        altered=typed_rollout(actor,graphs,draw)
    else:
        altered=evaluate(actor,graphs,draw)[:,0]
    actor.disabled=False
    actor.mode=None
    n,changed,effective,diff,relevant,num,den,shared,possible,top=totals.tolist()
    v=base.cpu().numpy()
    row=dict(group=group,seed=seed,mode=mode,draw=draw,graphs=len(v),first=first,
             decisions=int(n),changed=int(changed),affected=int(effective),changed_affected=int(relevant),
             mean_abs_delta=diff/n,affected_nodes=int(num),live_nodes=int(den),eligible_nodes=int(shared),
             eligible_states=int(possible),eligible_top=int(top),
             rcf=v.mean(),altered=altered.mean(),increase_pct=100*(altered.mean()/v.mean()-1))
    return row,[dict(group=group,seed=seed,mode=mode,draw=draw,id=i,rcf=x,altered=y)
                for i,(x,y) in enumerate(zip(v,altered))]


def typed_rollout(actor,graphs,draw):
    env=Communication(*graphs)
    rng=torch.Generator(device=env.edges.device).manual_seed(draw)
    result=torch.zeros_like(env.f)
    for t in range(env.edges.size(-1)):
        if not (env.f>0).any():
            break
        e,info=env.edges,env.info()
        actor.mode=None
        a=actor(e,info)
        actor.mode='R3.1'
        p=permutation(e,actor.mode,rng)
        z=actor(e,info,pack(e,p))
        z=torch.where((e[:,0]&e[:,1]).sum(-1)>=2,z,a)
        result-=env.step(z.argmax(1))
    assert (env.f==0).all() and torch.isfinite(result).all()
    return result.cpu().numpy()


def timing(root,groups):
    torch.set_num_threads(1)
    batches={}
    for n in (50,100,200):
        graphs=tuple(torch.cat([a[:10] for a in ts]) for ts in zip(*(read_dev(f,n,'cpu') for f in ('er','ba'))))
        env=Communication(*graphs)
        batches[n]=(env.edges,env.info())
    for g in groups:
        for seed in SEEDS:
            actor,_=load_actor(root,g,seed,device='cpu')
            predict=Predict(actor,device='cpu')
            for n,(e,x) in batches.items():
                samples=[]
                for i in range(len(e)):
                    a,b=e[i:i+1],x[i:i+1]
                    predict(a,b)
                    times=[]
                    for _ in range(5):
                        start=time.perf_counter()
                        predict(a,b).argmax(1)
                        times.append(1000*(time.perf_counter()-start))
                    samples.append(np.median(times))
                yield dict(group=g,seed=seed,N=n,graphs=len(samples),ms=np.median(samples))


@torch.no_grad()
def run(root,seeds,groups):
    torch.backends.cuda.matmul.allow_tf32=False
    states=list(common_states())
    graphs=read('val_uv')
    cov,rows,details,gates=[],[],[],[]
    for seed in seeds:
        for group in groups:
            actor,_=load_actor(root,group,seed)
            if group=='R1':
                for e,x,t in states:
                    cov.extend(coverage(e,seed,t,actor,x))
                probes=[(mode,draw) for mode in SHUFFLE for draw in DRAWS]
            else:
                for e,x,t in states:
                    actor.trace={}
                    actor(e,x)
                    h=actor.trace['h']
                    original=(actor.relation(h*h.flip(1)).sigmoid()-actor.relation(h.square()).sigmoid()).sigmoid()
                    for i,layer in enumerate(('C','D')):
                        mask=e[:,i].any(-1)
                        a=actor.trace['alpha'][:,i,:-1,0][mask]
                        change=a-original[:,i,:-1,0][mask]
                        gates.append(dict(group=group,seed=seed,stage=t,layer=layer,count=len(a),
                                          mean=float(a.mean()),std=float(a.std()),
                                          abs_change=float(change.abs().mean()),signed_change=float(change.mean()),
                                          abs_score=float(actor.trace['delta'][:,i,:,0][mask].abs().mean())))
                    actor.trace=None
                probes=[('off',73001)]
            for mode,draw in probes:
                row,detail=intervention(actor,graphs,group,seed,mode,draw)
                rows.append(row)
                details.extend(detail)
                print(row,flush=True)
    if cov:
        write(root/'coverage.csv',cov)
    if gates:
        write(root/'gates.csv',gates)
    write(root/'frozen.csv',rows)
    write(root/'frozen_graphs.csv',details)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--groups',nargs='+',default=('R1',)+STRUCT)
    p.add_argument('--timing',action='store_true')
    args=p.parse_args()
    root=HERE/'runs/main'
    if args.timing:
        with torch.no_grad():
            write(root/'timing.csv',list(timing(root,GROUPS)))
    else:
        run(root,args.seeds,args.groups)
