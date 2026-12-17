"""Monte Carlo diagnostic on new graphs, independently of validation and policy testing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from curve_policy import (CurvePolicy,MultiCritic,CriticSignals,SEEDS,GROUPS,K,
                          ROOT,PREV,read,sha,evaluate)
from score_curve import folder
from probe_def import sample_graphs
from analyze_curve import write
from test_curve import test

COUNT=512
REPEATS=8
GRAPH_SEED=962077


def fresh(root):
    seen=set()
    for p in (ROOT/'m1_m4/exp01_factorial/data').glob('*.jsonl'):
        if 'gmm' not in p.name:
            seen.update(json.loads(l)['sha256'] for l in p.read_text().splitlines())
    seen.update(json.loads(l)['sha256'] for l in (PREV/'runs/main/probe/graphs.jsonl').read_text().splitlines())
    graphs=sample_graphs(COUNT,GRAPH_SEED)
    with (root/'forecast_graphs.jsonl').open('w') as f:
        for i,(a,v,w) in enumerate(zip(*(z.cpu().numpy() for z in graphs))):
            h=hashlib.sha256(a.tobytes()+v.tobytes()).hexdigest()
            assert h not in seen
            seen.add(h)
            print(json.dumps(dict(seed=GRAPH_SEED,index=i,n=int(v.sum()),sha256=h,
                                  weights=hashlib.sha256(w.tobytes()).hexdigest())),file=f)
    return graphs


@torch.no_grad()
def assess(model,graphs,seed,group):
    env=CriticSignals(*graphs)
    x=torch.cat((env.info(),env.signals('E')),1)
    n0=env.n0.float()
    if group=='E':
        logits,v,_=model(env.edges,x,None)
        pred=None
    else:
        logits,v,pred,_=model(env.edges,x,n0)
        assert (pred>=0).all() and (pred<=1+1.e-6).all()
        torch.testing.assert_close(v,-pred.sum(1)/n0)
        if group=='monotone':
            masses=torch.cat((x[:,4:5],pred[:,:-1]),1)-pred
            assert masses.min()>=-1.e-6
            torch.testing.assert_close(masses.sum(1),x[:,4])
            moment=(masses*torch.arange(K,device=v.device)).sum(1)
            torch.testing.assert_close(-moment/n0,v,atol=1.e-6,rtol=1.e-5)
    # Draw complete independent continuations from each model's own frozen policy.
    curves=[]
    for rep in range(REPEATS):
        torch.manual_seed(seed*100+rep)
        env=CriticSignals(*graphs)
        y=torch.zeros(COUNT,K,device='cuda')
        for t in range(K):
            active=env.f>0
            if not active.any():
                break
            a=model.actor(env.edges,env.info()).masked_fill(~active[:,None],0)
            env.step(torch.multinomial(a.softmax(1),1)[:,0])
            y[:,t]=env.f.float()
        assert (env.f==0).all() and (y[:,1:]<=y[:,:-1]+1.e-6).all()
        curves.append(y)
    obs=torch.stack(curves).mean(0)
    truth=-obs.sum(1)/n0
    row=dict(group=group,seed=seed,graphs=COUNT,draws=REPEATS,
             value_rmse=float((v-truth).square().mean().sqrt()),
             value_bias=float((v-truth).mean()),curve_rmse='',rise_fraction='',mean_upward_step='')
    if pred is not None:
        delta=pred[:,1:]-pred[:,:-1]
        row.update(curve_rmse=float((obs-pred).square().mean().sqrt()),
                   rise_fraction=float((delta>1.e-6).any(1).float().mean()),
                   mean_upward_step=float(delta.clamp_min(0).sum(1).mean()))
    arrays=dict(actual=torch.stack(curves).cpu().numpy(),value=v.cpu().numpy(),n0=n0.cpu().numpy())
    if pred is not None:
        arrays['forecast']=pred.cpu().numpy()
    return row,arrays


@torch.no_grad()
def run(root):
    with torch.enable_grad():
        test()
    graphs=fresh(root)
    rows=[]
    max_diff=0.
    val=read('val_uv')
    for seed in SEEDS:
        ref=json.loads((folder(root,'E',seed)/'config.json').read_text())
        for group in ('E',*GROUPS):
            source=folder(root,group,seed)
            hist=list(map(json.loads,(source/'train.jsonl').read_text().splitlines()))
            model=(MultiCritic(32,'E') if group=='E' else CurvePolicy(32,group)).cuda().eval()
            torch.backends.cuda.matmul.allow_tf32=True
            for tag,expected in [('last',hist[-1]),('best',min(hist,key=lambda r:r['rcf']))]:
                state=torch.load(source/(tag+'.pt'),weights_only=True,map_location='cpu')
                assert state['metrics']==expected
                cfg=state['config']
                assert cfg['group']==group
                for k in ref.keys()-{'out','group','critic_parameters'}:
                    assert cfg[k]==ref[k],(group,k)
                model.actor.load_state_dict(state['model'])
                model.critic.load_state_dict(state['critic'])
                assert sum(p.numel() for p in model.actor.parameters())==7925
                assert sum(p.numel() for p in model.critic.parameters())==(1313 if group=='E' else 2897)
                if tag=='last' and expected==min(hist,key=lambda r:r['rcf']):
                    continue
                drift=abs(float(evaluate(model.actor,val).mean())-expected['rcf'])
                assert drift<1.e-6
                max_diff=max(max_diff,drift)
            torch.backends.cuda.matmul.allow_tf32=False
            row,arrays=assess(model,graphs,seed,group)
            rows.append(row)
            np.savez_compressed(root/f'forecast_{group}_{seed}.npz',**arrays)
            print(row,flush=True)
    write(root/'forecast.csv',rows)
    print('Verified all 18 checkpoints. Max absolute validation error:',max_diff)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    run(p.parse_args().root)
