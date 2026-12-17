"""Degree-preserving perturbations of the fitted joint branch, with paired trajectories."""
from pathlib import Path
import torch
import numpy as np
from policy import evaluate,SEEDS,read,Communication,load_actor,HERE,features,read_dev,GROUPS
from m2.exp08_coverage_relay.coverage_actor import factors,scaled_relay,Mechanism
from structure import write
from time import perf_counter

class Swap(Mechanism):
    def messages(self,a,h,p):
        d=a.sum(-1)
        w,mass=factors(a,'C')
        x=self.sender(h).tanh()
        pooled=(w@x)/d[...,None].clamp_min(1)
        gate=self.receiver(torch.cat((h,h.flip(1)),-1)).sigmoid()
        q=scaled_relay(a)
        if self.setting!='base':
            rank=(d.double()+torch.rand(d.shape,generator=self.gen,device=d.device,dtype=torch.double)).argsort(-1)
            degree=d.gather(-1,rank)
            ids=torch.arange(d.size(-1),device=d.device).expand_as(rank)
            start=torch.where(degree!=degree.roll(1,-1),ids,0).cummax(-1).values
            nxt=torch.where((degree!=degree.roll(-1,-1))|(ids==ids.size(-1)-1),start,ids+1)
            perm=torch.empty_like(rank).scatter_(-1,rank,rank.gather(-1,nxt))
            assert d.equal(d.gather(2,perm)) and torch.equal(perm.sort(-1).values,ids)
            if self.setting[-1]=='C':
                perm[:,1]=ids[:,1]
            elif self.setting[-1]=='D':
                perm[:,0]=ids[:,0]
            prev=torch.cat((mass,q),-1)
            if 'k' in self.setting:
                mass=mass.gather(2,perm[...,None])
            if 'q' in self.setting:
                q=q.gather(2,perm[...,None])
            self.changed=(torch.cat((mass,q),-1)!=prev).any(-1)
        msg=mass*self.pair(pooled,pooled.flip(1),(d.flip(1)>0).float()[...,None])
        return self.out(gate*msg)+self.q_out(q)

@torch.no_grad()
def probe(root):
    torch.backends.cuda.matmul.allow_tf32=False
    graphs=read('val_uv')
    details,rows=[],[]
    for seed in SEEDS:
        fitted,_=load_actor(root,'CQ',seed)
        model=Swap('CQ').cuda().eval()
        model.load_state_dict(fitted.state_dict())
        for mode in ('base','kC','kD','qC','qD','kB','qB','kqB'):
            for draw in ((912,) if mode=='base' else (912,913,914)):
                model.setting=mode
                model.gen=torch.Generator(device='cuda').manual_seed(draw)
                env=Communication(*graphs)
                area=torch.zeros_like(env.f)
                for step in range(50):
                    if not (env.f>0).any():
                        break
                    logits=model(env.edges,env.info())
                    if step==0:
                        if mode=='base':
                            assert logits.equal(fitted(env.edges,env.info()))
                            orig=logits.argmax(1)
                            changed=[0,0]
                        else:
                            changed=model.changed.sum((0,2)).tolist()
                        first=int((orig!=logits.argmax(1)).sum())
                    area-=env.step(logits.argmax(1))
                assert (env.f==0).all() and torch.isfinite(area).all()
                v=area.cpu().numpy()
                if mode=='base':
                    ref=v
                    np.testing.assert_array_equal(ref,evaluate(fitted,graphs)[:,0])
                rows.append(dict(seed=seed,mode=mode,draw=draw,first_changed=first,
                                 moved_C=changed[0],moved_D=changed[1],rcf=v.mean(),
                                 increase_pct=100*(v.mean()/ref.mean()-1)))
                details.extend(dict(seed=seed,mode=mode,draw=draw,graph=i,rcf=s) for i,s in enumerate(v))
        print('CQ perturbations done',seed,flush=True)
    write(root/'frozen.csv',rows)
    write(root/'frozen_graphs.csv',details)
    stats=[]
    for mode in dict.fromkeys(r['mode'] for r in rows):
        z=[r for r in rows if r['mode']==mode]
        v=np.array([np.mean([r['rcf'] for r in z if r['seed']==s]) for s in SEEDS])
        if mode=='base':
            ref=v
        stats.append(dict(mode=mode,rcf=v.mean(),increase_pct=100*(v.mean()/ref.mean()-1),
                          first_pct=100*np.mean([r['first_changed'] for r in z])/512,
                          **dict(zip(map(str,SEEDS),100*(v/ref-1)))))
    write(root/'frozen_summary.csv',stats)


@torch.no_grad()
def timing(root):
    torch.set_num_threads(1)
    rows=[]
    for n in (50,100,200):
        graphs=tuple(torch.cat([a[:10] for a in pair]) for pair in zip(*(read_dev(f,n,'cpu') for f in ('er','ba'))))
        env=Communication(*graphs)
        for group in GROUPS:
            for seed in SEEDS:
                actor,_=load_actor(root,group,seed,device='cpu')
                times=[]
                for j in range(20):
                    e,x,w=env.edges[j:j+1],env.info()[j:j+1],env.weights[j:j+1]
                    samples=[]
                    for _ in range(6):
                        start=perf_counter()
                        build=features(group,e,w)
                        actor(e,x,build(e) if build else None).argmax(1)
                        samples.append(1000*(perf_counter()-start))
                    times.append(np.median(samples[1:]))
                rows.append(dict(group=group,seed=seed,N=n,ms=np.median(times)))
    write(root/'timing.csv',rows)

if __name__=='__main__':
    probe(HERE/'runs/main')
    timing(HERE/'runs/main')
