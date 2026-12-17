"""Independent CPU rollout replay, feature isolation and matched archive checks."""
import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from joint import ROOT, ActorCritic, Standard, GROUPS, SEEDS, read, rollout, sha
from check import ref


def stable(adj, live, w):
    # CPU reference uses raw edges, fixed point stripping and independent
    # connected-component refinement. Electric connectivity is layer-specific.
    while True:
        keep = live & adj[:,:,live].any(2).all(0)
        if np.array_equal(live,keep):
            break
        live = keep
    g = adj & live[None,:,None] & live[None,None,:]
    parts = [np.flatnonzero(live)] if live.any() else []
    for j, layer in enumerate(itertools.cycle(g)):
        new = []
        for group in parts:
            num, lab = connected_components(layer[np.ix_(group,group)], directed=False)
            new.extend(group[lab == k] for k in range(num))
        if j and len(new) == len(parts):
            break
        parts = new
    rank = max(map(len,parts),default=0)
    c = np.stack((ref(g[0]*w.astype(float)),ref(g[1].astype(float))))
    return live, rank, c


def fused(c, scale):
    x,y = c/scale[:,None,None]
    return np.divide(2*x*y,x+y,out=np.zeros_like(x),where=x+y>0).sum()


@torch.no_grad()
def replay():
    graphs = tuple(t[:32] for t in read('val_uv'))
    a = SimpleNamespace(group='asymmetric', gamma=1., lam=.95)
    torch.manual_seed(302)
    net = ActorCritic(32).cuda()
    torch.manual_seed(302)
    std = Standard(32).cuda()
    torch.manual_seed(121)
    data, details = rollout(net, graphs, a, diagnostic=True)
    torch.manual_seed(121)
    base = rollout(std, graphs, SimpleNamespace(group='standard',gamma=1.,lam=.95))
    for name in ('edges','action','old_logp','returns','advantage'):
        torch.testing.assert_close(data[name],base[name])
    net.critic[0].weight[:,-1].fill_(.5)
    x = data['info']
    y = x.clone()
    y[:,4] = 0.
    l0, v0, _ = net(data['edges'], x, None)
    l1, v1, _ = net(data['edges'], y, None)
    assert torch.equal(l0,l1) and not torch.equal(v0,v1)
    logp = l0.log_softmax(1).gather(1,data['action'][:,None]).flatten()
    torch.testing.assert_close(logp,data['old_logp'],atol=1e-5,rtol=1e-5)
    r, valid, val, actions, info = [x.cpu().numpy() for x in details]
    adj, alive, weights = [x.cpu().numpy() for x in graphs]
    max_f, max_r, tail = 0.,0.,0
    for i in range(len(adj)):
        live, rank, c = stable(adj[i],alive[i].copy(),weights[i])
        n0, l0 = live.sum(), max(rank,1)
        scale = c.sum((1,2))/(c>0).sum((1,2))
        total = fused(c,scale)
        f = 1.
        for j in range(len(r)):
            assert (f>0) == valid[j,i]
            if not valid[j,i]:
                assert r[j,i] == 0.
                continue
            max_f = max(max_f,abs(info[j,i,4]-f))
            action = actions[j,i]
            assert live[action]
            live[action] = False
            old_rank = rank
            tail += int(old_rank<=1)
            live, rank, c = stable(adj[i],live,weights[i])
            after = fused(c,scale)/total
            assert 0 <= after <= f+1e-9
            f = after
            s = (old_rank>1)*rank/l0
            expected = -.5*(s+f)/n0
            max_r = max(max_r,abs(r[j,i]-expected))
        assert f==0 and rank<=1
    assert max_f < 1.e-6 and max_r < 1.e-8
    adv = np.zeros_like(r)
    for t in reversed(range(len(r))):
        target = r[t].copy()
        if t+1 < len(r):
            target += (val[t+1] + .95*adv[t+1])*valid[t+1]
        adv[t] = (target-val[t])*valid[t]
    np.testing.assert_allclose(data['advantage'].cpu(),adv[valid],atol=1.e-6)
    print('CPU replay of',len(adj),'episodes,',int(valid.sum()),'actions,',tail,'functional tail actions')
    print('Max absolute pre-action F and reward errors:',max_f,max_r)
    print('Actor isolation, matched initial policies, stored probabilities and GAE verified.')


def archive(root):
    manifest = json.loads((root/'sha256.json').read_text())
    source = json.loads((ROOT/'m1_m4/exp01_factorial/audit/data.json').read_text())
    for filename, expected in manifest.items():
        p = ROOT/filename
        assert sha(p)==expected, filename
        if p.parent.name=='data':
            assert source[p.stem]['data_sha256' if p.suffix=='.pt' else 'sha256']==expected
    print('Verified',len(manifest),'hashes, including archived graph and sample lists.')
    for seed in SEEDS:
        configs = []
        for group in GROUPS:
            folder = root/group/str(seed)
            cfg = json.loads((folder/'config.json').read_text())
            configs.append(cfg)
            assert cfg['seed']==seed and cfg['group']==group
            assert cfg['privileged']==('F_t' if group=='asymmetric' else None)
            rows = list(map(json.loads,(folder/'train.jsonl').read_text().splitlines()))
            assert [r['update'] for r in rows] == [250,500,1000,1500,2000,2500]
            for label, row in [('best',min(rows,key=lambda r:r['joint'])),('last',rows[-1])]:
                state = torch.load(folder/(label+'.pt'),map_location='cpu',weights_only=True)
                assert state['metrics']==row and state['config']==cfg
                model = (ActorCritic if group=='asymmetric' else Standard)(32)
                model.actor.load_state_dict(state['model'])
                model.critic.load_state_dict(state['critic'])
                assert sum(p.numel() for p in model.actor.parameters())==7925
                if group=='asymmetric':
                    assert model.critic[0].weight[:,-1].norm()>0
        for k in configs[0].keys()-{'group','privileged','critic_parameters'}:
            assert configs[0][k]==configs[1][k], k
    print('Same initial actors and training settings, all best and last checkpoints verified.')
    torch.backends.cuda.matmul.allow_tf32 = True
    from joint import evaluate, METRICS
    val = read('val_uv')
    drift = 0.
    for group in GROUPS:
        for seed in SEEDS:
            path = root/group/str(seed)
            model = Standard(32).cuda().eval()
            seen = set()
            for tag in ('best','last'):
                state = torch.load(path/(tag+'.pt'),map_location='cpu',weights_only=True)
                metrics = state['metrics']
                if metrics['update'] in seen:
                    continue
                model.actor.load_state_dict(state['model'])
                scores = evaluate(model.actor,val).mean(0)
                expected = np.array([metrics[k] for k in METRICS])
                drift = max(drift,abs(scores-expected).max())
                seen.add(metrics['update'])
    assert drift < 1.e-6, drift
    print('Maximum absolute validation metric difference after checkpoint reload:',drift)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',nargs='?',type=Path,default=Path('runs/main'))
    p.add_argument('--replay-only',action='store_true')
    args = p.parse_args()
    replay()
    if not args.replay_only:
        archive(args.root)
