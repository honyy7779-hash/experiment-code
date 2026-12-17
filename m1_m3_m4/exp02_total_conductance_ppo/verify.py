"""Independent CPU rollout replay, feature isolation and matched archive checks."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from train import ROOT, ActorCritic, Standard, GROUPS, SEEDS, read, rollout, sha
from check import ref


def stable(adj, live, w):
    # Independent CPU cascade and layer-specific grounded Laplacians.
    while True:
        keep = live & adj[:,:,live].any(2).all(0)
        if np.array_equal(live,keep):
            break
        live = keep
    g = adj & live[None,:,None] & live[None,None,:]
    c = np.stack((ref(g[0]*w.astype(float)),ref(g[1].astype(float))))
    return live, c


def fused(c, scale):
    x,y = c/scale[:,None,None]
    return np.divide(2*x*y,x+y,out=np.zeros_like(x),where=x+y>0).sum() * .5


@torch.no_grad()
def replay():
    from functional import Communication
    # Equal topology, unequal weights. The remaining fraction depends on which
    # component was removed, even though both actions leave two devices.
    adj = torch.zeros(2,2,4,4,device='cuda',dtype=torch.bool)
    adj[:,:,0,1] = adj[:,:,1,0] = adj[:,:,2,3] = adj[:,:,3,2] = True
    w = adj[:,0].double()
    w[:,0,1] = w[:,1,0] = 9.
    env = Communication(adj,torch.ones(2,4,device='cuda',dtype=torch.bool),w)
    reward = env.step(torch.tensor([0,2],device='cuda'))
    np.testing.assert_allclose(env.f.cpu(),[7/34,27/34],atol=1e-12,rtol=0)
    np.testing.assert_allclose(reward.cpu(),[-7/136,-27/136],atol=1e-12,rtol=0)
    print('Equal topology, unequal conductance, retained fractions:',env.f.tolist())
    # Pair (0,2) communicates via node 1 in layer C and node 3 in layer D.
    # Neither path lies inside the common pair, but conductance is positive.
    a = torch.zeros(1,2,7,7,device='cuda',dtype=torch.bool)
    for layer, edges in enumerate([[(0,1),(1,2),(3,4),(5,6)],[(0,3),(3,2),(1,4),(5,6)]]):
        for i,j in edges:
            a[0,layer,i,j] = a[0,layer,j,i] = True
    env = Communication(a,torch.ones(1,7,device='cuda',dtype=torch.bool),a[:,0].double())
    env.step(torch.tensor([5],device='cuda'))
    np.testing.assert_allclose(env.f.cpu(),[1/3],atol=1e-12,rtol=0)
    env.step(torch.tensor([1],device='cuda'))
    assert env.f.item()==0
    print('Distinct relay paths verified: positive residual F, then zero.')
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
    max_f, max_r = 0.,0.
    for i in range(len(adj)):
        live, c = stable(adj[i],alive[i].copy(),weights[i])
        n0, area = live.sum(), 0.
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
            live, c = stable(adj[i],live,weights[i])
            after = fused(c,scale)/total
            assert 0 <= after <= f+1e-9
            f = after
            area += f/n0
            expected = -f/n0
            max_r = max(max_r,abs(r[j,i]-expected))
        assert f==0
        np.testing.assert_allclose(-r[:,i].sum(dtype=float),area,atol=1.e-8,rtol=0)
    assert max_f < 1.e-6 and max_r < 1.e-8
    adv = np.zeros_like(r)
    for t in reversed(range(len(r))):
        target = r[t].copy()
        if t+1 < len(r):
            target += (val[t+1] + .95*adv[t+1])*valid[t+1]
        adv[t] = (target-val[t])*valid[t]
    np.testing.assert_allclose(data['advantage'].cpu(),adv[valid],atol=1.e-6)
    print('CPU replay of',len(adj),'episodes,',int(valid.sum()),'actions, including terminal rewards')
    print('Max absolute pre-action F and reward errors:',max_f,max_r)
    print('Actor isolation, matched initial policies, stored probabilities and GAE verified.')


def compare_frozen(root):
    # Recompute the same RCF for the frozen policies, matching individual graph IDs.
    old = ROOT/'m1_m3_m4/exp01_conductance_ppo/runs/main/scores.csv'
    def rows(file, groups):
        with file.open() as f:
            return {(groups[r['group']],r['seed'],r['checkpoint'],r['update'],r['id']):float(r['rcf'])
                    for r in csv.DictReader(f) if r['group'] in groups}
    groups = dict(asymmetric='mixed',transfer='transfer',original='original')
    before = rows(old, groups)
    after = rows(root/'scores.csv', {g:g for g in groups.values()})
    assert before.keys()==after.keys() and len(before)==16000
    drift = max(abs(before[k]-after[k]) for k in before)
    assert drift < 1.e-9, drift
    print('Frozen checkpoints,',len(after),'RCF entries, max absolute difference:',drift)


def archive(root):
    manifest = json.loads((root/'sha256.json').read_text())
    source = json.loads((ROOT/'m1_m4/exp01_factorial/audit/data.json').read_text())
    for filename, expected in manifest.items():
        p = ROOT/filename
        assert sha(p)==expected, filename
        if p.parent.name=='data':
            assert source[p.stem]['data_sha256' if p.suffix=='.pt' else 'sha256']==expected
    print('Verified',len(manifest),'hashes, including archived graph and sample lists.')
    compare_frozen(root)
    for seed in SEEDS:
        configs = []
        for group in GROUPS:
            folder = root/group/str(seed)
            cfg = json.loads((folder/'config.json').read_text())
            configs.append(cfg)
            assert cfg['objective']=='total_conductance' and cfg['reward']=='-F_after/N0'
            assert cfg['selection']=='min validation rcf' and 'alpha' not in cfg
            assert cfg['seed']==seed and cfg['group']==group
            assert cfg['privileged']==('F_t' if group=='asymmetric' else None)
            rows = list(map(json.loads,(folder/'train.jsonl').read_text().splitlines()))
            assert [r['update'] for r in rows] == [250,500,1000,1500,2000,2500]
            for label, row in [('best',min(rows,key=lambda r:r['rcf'])),('last',rows[-1])]:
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
    from train import evaluate, METRICS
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
