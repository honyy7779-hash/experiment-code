"""Replay node inputs against independent CPU solves and audit archived checkpoints."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from node_policy import (HERE, ROOT, PREVIOUS, MultiCritic, NodePolicy, SEEDS, evaluate,
                         digest, read, sha)
from test_node import smoke
from train_node import rollout
from verify import stable,fused


@torch.no_grad()
def replay():
    graphs=tuple(x[:32] for x in read('val_uv'))
    torch.manual_seed(105)
    net=NodePolicy().cuda()
    data,details=rollout(net,graphs,SimpleNamespace(gamma=1.,lam=.95),diagnostic=True)
    r,valid,_,actions,info=[x.cpu().numpy() for x in details]
    expected=np.zeros((*valid.shape,2,graphs[0].size(-1)))
    raw,alive,w=[x.cpu().numpy() for x in graphs]
    max_err=0.
    for i in range(len(raw)):
        live,c=stable(raw[i],alive[i].copy(),w[i])
        n0=live.sum()
        scale=c.sum((1,2))/(c>0).sum((1,2))
        initial=fused(c,scale)
        f=1.
        for t in range(len(valid)):
            assert bool(valid[t,i])==(f>0)
            if not valid[t,i]:
                assert r[t,i]==0
                continue
            rows=c.sum(-1)
            expected[t,i]=rows/rows.max(1,keepdims=True)
            assert live[actions[t,i]] and abs(info[t,i,4]-f)<1.e-6
            live[actions[t,i]]=False
            live,c=stable(raw[i],live,w[i])
            f=fused(c,scale)/initial
            max_err=max(max_err,abs(r[t,i]+f/n0))
        assert f==0
    error=np.abs(expected[valid]-data['weight'].cpu().numpy()).max()
    assert error<1.e-6 and max_err<1.e-8
    print('CPU replay:',len(raw),'graphs,',int(valid.sum()),'actions. Maximum feature and reward errors:',error,max_err)


@torch.no_grad()
def archive(root):
    val=read('val_uv')
    torch.backends.cuda.matmul.allow_tf32=True
    drift=0.
    for s in SEEDS:
        old=PREVIOUS/'runs/main/E'/str(s)
        new=root/'node'/str(s)
        cfg=json.loads((new/'config.json').read_text())
        ref=json.loads((old/'config.json').read_text())
        for k in ref.keys()-{'group','parameters','out','initial_actor'}:
            assert ref[k]==cfg[k],(k,s)
        assert cfg['parameters']==7957 and cfg['privileged']==['F_t','D_t','P_t']
        torch.manual_seed(s)
        base=MultiCritic(32,'E')
        torch.manual_seed(s)
        net=NodePolicy()
        assert digest(base.actor)==ref['initial_actor'] and digest(net.actor)==cfg['initial_actor']
        for k,x in base.state_dict().items():
            actual=net.state_dict()[k]
            if k=='actor.initial.weight':
                assert not actual[:,2].any()
                actual=actual[:,:2]
            assert torch.equal(x,actual),k
        net.cuda().eval()
        h=list(map(json.loads,(new/'train.jsonl').read_text().splitlines()))
        for tag,row in [('best',min(h,key=lambda r:r['rcf'])),('last',h[-1])]:
            state=torch.load(new/(tag+'.pt'),map_location='cpu',weights_only=True)
            assert state['metrics']==row and state['config']==cfg
            net.actor.load_state_dict(state['model'])
            net.critic.load_state_dict(state['critic'])
            assert net.actor.initial.weight[:,2].norm()>0
            drift=max(drift,abs(float(evaluate(net.actor,val).mean())-row['rcf']))
    assert drift<1.e-6
    print('All common weights, initial critic, hyperparameters and 6 new checkpoints verified. Maximum validation drift:',drift)
    sources=[*HERE.glob('*.py'),ROOT/'m2/exp01_node_conductance/node_actor.py',PREVIOUS/'runs/main/sha256.json']
    for pattern in ['*.csv','*.json','*.pt','*.jsonl','*.png']:
        sources.extend(p.resolve() for p in root.rglob(pattern) if p.name!='sha256.json')
    manifest={str(p.relative_to(ROOT)):sha(p) for p in sources}
    path=root/'sha256.json'
    if path.exists():
        assert json.loads(path.read_text())==manifest
    else:
        path.write_text(json.dumps(manifest,indent=2,sort_keys=True))
    print('Experiment hashes:',len(manifest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--replay-only',action='store_true')
    args=p.parse_args()
    smoke()
    replay()
    if not args.replay_only:
        archive(args.root)
