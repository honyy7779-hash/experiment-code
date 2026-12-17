"""Independent signal replay and archive checks for D/E/F."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from features import (ROOT, HERE, PREV, FIELDS, SEEDS, GROUPS, MultiCritic,
                      Standard, ActorCritic, sha, read, evaluate)
from train_def import rollout
from score_def import folder, check_archive, ARCHIVE
from verify import stable, fused
from smoke_def import check


def cpu_values(c,scale,initial,n):
    # Use unique unordered pairs, in contrast to the GPU's symmetric sums.
    i,j=np.triu_indices(c.shape[-1],1)
    a,b=c[:,i,j]
    x,y=a/scale[0],b/scale[1]
    denom=n*(n-1)/2
    return np.array([fused(c,scale)/initial,abs(x-y).sum()/(x+y).sum(),
                     ((a>0)&(b>0)).sum()/denom,a.sum()/denom,b.sum()/denom])


@torch.no_grad()
def cpu_replay():
    graphs=tuple(t[:32] for t in read('val_uv'))
    torch.manual_seed(789)
    net=MultiCritic(32,'F').cuda()
    data,details=rollout(net,graphs,SimpleNamespace(group='F',gamma=1.,lam=.95),diagnostic=True)
    r,valid,_,acts,info=[x.cpu().numpy() for x in details]
    raw,alive,weights=[x.cpu().numpy() for x in graphs]
    max_err=np.zeros(5)
    reward_err=0.
    for i in range(len(raw)):
        live,c=stable(raw[i],alive[i].copy(),weights[i])
        n=alive[i].sum()
        n0=live.sum()
        scale=c.sum((1,2))/(c>0).sum((1,2))
        initial=fused(c,scale)
        f=1.
        area=0.
        for t in range(len(r)):
            assert bool(valid[t,i])==(f>0)
            if not valid[t,i]:
                assert r[t,i]==0
                continue
            expect=cpu_values(c,scale,initial,n)
            max_err=np.maximum(max_err,abs(expect-info[t,i,4:]))
            act=acts[t,i]
            assert live[act]
            live[act]=False
            live,c=stable(raw[i],live,weights[i])
            f=fused(c,scale)/initial
            area+=f/n0
            reward_err=max(reward_err,abs(r[t,i]+f/n0))
        assert f==0
        np.testing.assert_allclose(-r[:,i].sum(dtype=float),area,atol=1.e-8,rtol=0)
    assert (max_err<1.e-6).all() and reward_err<1.e-8
    print('Independent CPU replay:',len(raw),'graphs,',len(data['action']),'actions')
    print('Maximum errors for F, mismatch, pair share, control and data:',max_err.tolist())
    print('Maximum reward error:',reward_err)


def check_probe(root):
    path=root/'probe'
    rows=list(map(json.loads,(path/'graphs.jsonl').read_text().splitlines()))
    assert len(rows)==len(set(r['sha256'] for r in rows))==7168
    for seed in SEEDS:
        for budget in (60,180):
            file=path/f'seed{seed}_{budget}'
            state=torch.load(str(file)+'.pt',weights_only=True,map_location='cpu')
            assert state['source_sha256']==sha(folder(root,'A',seed)/'best.pt')
            z=np.load(str(file)+'.npz')
            assert list(z['groups'])==list(FIELDS)
            assert np.all(z['epochs']==z['validation'].argmin(0)+1)
            assert len(z['steps'])==2048 and np.all(z['steps']>0)
            np.testing.assert_array_equal(np.bincount(z['ids']),z['steps'])
            for k,g in enumerate(FIELDS):
                expected=np.arange(41)<36+len(FIELDS[g])
                np.testing.assert_array_equal(state['state']['mask'][k,0],expected)
                mse=np.bincount(z['ids'],weights=(z['estimates'][k]-z['y'])**2)/z['steps']
                np.testing.assert_allclose(mse,z['mse'][k],rtol=1.e-6,atol=1.e-10)
    print('Validated all 6 frozen-policy archives, masks, epoch choices and per-episode MSE.')


@torch.no_grad()
def models(root):
    check_archive()
    torch.backends.cuda.matmul.allow_tf32=True
    val=read('val_uv')
    drift=0.
    for seed in SEEDS:
        ref=json.loads((folder(root,'B',seed)/'config.json').read_text())
        for g in FIELDS:
            folder_g=folder(root,g,seed)
            cfg=json.loads((folder_g/'config.json').read_text())
            for key in ref.keys()-{'group','privileged','critic_parameters','out'}:
                assert cfg[key]==ref[key],(g,seed,key)
            assert cfg['parameters']==7925 and cfg['critic_parameters']==1217+32*len(FIELDS[g])
            if g in GROUPS:
                assert cfg['privileged']==list(FIELDS[g])
            rows=list(map(json.loads,(folder_g/'train.jsonl').read_text().splitlines()))
            assert [r['update'] for r in rows]==[250,500,1000,1500,2000,2500]
            best=min(rows,key=lambda r:r['rcf'])
            if g=='A':
                net=Standard(32)
            elif g=='B':
                net=ActorCritic(32)
            else:
                net=MultiCritic(32,g)
            net=net.cuda().eval()
            for tag,row in [('best',best),('last',rows[-1])]:
                state=torch.load(folder_g/(tag+'.pt'),map_location='cpu',weights_only=True)
                assert state['config']==cfg and state['metrics']==row
                net.actor.load_state_dict(state['model'])
                net.critic.load_state_dict(state['critic'])
                if g in GROUPS:
                    assert (net.critic[0].weight[:,36:].norm(dim=0)>0).all()
                if tag=='last' and best==rows[-1]:
                    continue
                actual=float(evaluate(net.actor,val).mean())
                drift=max(drift,abs(row['rcf']-actual))
    assert drift<1.e-6,drift
    print('Matched configuration, initial actor hashes and 30 checkpoints verified. Maximum validation RCF drift:',drift)


def manifest(root):
    files=list(HERE.glob('*.py'))+[ARCHIVE/'sha256.json']
    for ext in ('*.csv','*.jsonl','*.json','*.npz','*.pt','*.png'):
        files.extend(p for p in root.rglob(ext) if p.name!='sha256.json')
    hashes={str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
    dest=root/'sha256.json'
    if dest.exists():
        assert json.loads(dest.read_text())==hashes
    else:
        dest.write_text(json.dumps(hashes,indent=2,sort_keys=True))
    print('Experiment hashes:',len(hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--replay-only',action='store_true')
    args=p.parse_args()
    check()
    cpu_replay()
    if not args.replay_only:
        check_probe(args.root)
        models(args.root)
        assert (args.root/'paired.csv').is_file()
        manifest(args.root)
