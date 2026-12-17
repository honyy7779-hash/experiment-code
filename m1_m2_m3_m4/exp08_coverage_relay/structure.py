"""Validation-only counterfactual deletions at shared states. Never used in PPO."""
import csv
import numpy as np
import torch
from policy import read,Communication,HERE
from m2.exp08_coverage_relay.coverage_actor import second,unit_relay


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def within_group(x,labels):
    _,ix=np.unique(labels,return_inverse=True)
    means=np.stack([np.bincount(ix,weights=z)/np.bincount(ix) for z in x.T],1)
    return x-means[ix]


def corr(x,y):
    return np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))


def summarize(table):
    rows=[]
    for t in [0,5,10]:
        v=table[table[:,0]==t]
        for layer,name in enumerate(('control','data')):
            x=v[:,[5+layer,7+layer,9,10]]
            # Regress out graph-by-degree means before measuring association.
            for match,labels in [('graph',v[:,1]),('degree',v[:,1]*100+v[:,3+layer]),
                                 ('both_degrees',v[:,1]*10000+v[:,3]*100+v[:,4])]:
                _,idx,size=np.unique(labels,return_inverse=True,return_counts=True)
                k,q,y,c=within_group(x,labels).T
                def residual(u,z):
                    return u-z*(u@z)/(z@z)
                rows.append(dict(stage=t,layer=name,match=match,nodes=len(v),
                                 non_singleton=int((size[idx]>1).sum()),k_q=corr(k,q),
                                 k_loss=corr(k,y),q_loss=corr(q,y),
                                 k_loss_given_q=corr(residual(k,q),residual(y,q)),
                                 q_loss_given_k=corr(residual(q,k),residual(y,k)),
                                 k_cascade=corr(k,c),q_cascade=corr(q,c)))
    return rows


@torch.no_grad()
def run(root):
    torch.backends.cuda.matmul.allow_tf32=False
    env=Communication(*read('val_uv'))
    rng=torch.Generator(device='cuda').manual_seed(651)
    tables=[]
    for step in range(11):
        if step in (0,5,10):
            graph,move=(env.alive & (env.f[:,None]>0)).nonzero(as_tuple=True)
            a=env.edges.double()
            d=a.sum(-1)
            k=second(a).sum(-1)
            q=unit_relay(a)[...,0]
            loss=[]
            count=[]
            for ids,action in zip(graph.split(512),move.split(512)):
                # Use each actual graph's initial normalization throughout.
                sim=object.__new__(Communication)
                for attr in ('edges','alive','weights','total','size','count','covered','scale','initial','f','n0'):
                    setattr(sim,attr,getattr(env,attr)[ids])
                sim.ids=env.ids
                sim.step(action)
                loss.append(env.f[ids]-sim.f)
                count.append(env.alive[ids].sum(1)-sim.alive.sum(1)-1)
            row=torch.stack((graph*0+step,graph,move,*d[graph,:,move].unbind(1),
                             *k[graph,:,move].unbind(1),*q[graph,:,move].unbind(1),
                             torch.cat(loss),torch.cat(count)),1)
            assert torch.isfinite(row).all() and row[:,9].min()>=-1e-8 and row[:,10].min()>=0
            tables.append(row.cpu().numpy())
            print(step,len(row),flush=True)
        if step<10:
            priority=torch.rand(env.alive.shape,generator=rng,device='cuda')
            env.step(priority.masked_fill(~env.alive,-1).argmax(1))
    data=np.concatenate(tables)
    np.savetxt(root/'deletions.csv',data,delimiter=',',comments='',
               header='stage,graph,node,d_C,d_D,k_C,k_D,q_C,q_D,delta_F,extra_removed',
               fmt=['%d']*7+['%.15g']*3+['%d'])
    results=summarize(data)
    write(root/'association.csv',results)
    for r in results:
        if r['match']=='both_degrees':
            print(r)


if __name__=='__main__':
    run(HERE/'runs/main')
