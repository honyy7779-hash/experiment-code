"""Independent CPU checks for conductance, cached PPO features, rewards and GAE."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from path_policy import (HERE, ROOT, OLD, PREV, ActorCritic, PathPolicy, SEEDS,
                         GROUPS, evaluate, read, sha)
from test_paths import reference
from train_paths import digest, rollout
from benchmark_paths import verify_baseline
from check import ref


def stable(adj, live, control):
    while True:
        keep = live & adj[:,:,live].any(2).all(0)
        if np.array_equal(keep, live):
            break
        live = keep
    w = (adj & live[None,:,None] & live[None,None,:]).astype(float)
    w[0] *= control
    return live, w, np.stack([ref(layer) for layer in w])


def fused(c, scale):
    x, y = c/scale[:,None,None]
    return np.divide(x*y, x+y, out=np.zeros_like(x), where=x+y>0).sum()


def cpu_encode(w, c):
    two, share = reference(w)
    b = w + two
    assert (b-c).max() < 1e-9 and (b >= w).all()
    degree = (w>0).sum(1)
    peak = degree.max()
    def scale(x):
        return peak*x/max(1., x.sum(1).max())
    reach = peak*(c>0).sum(1)/max(1, (degree>0).sum()-1)
    return np.vstack((w, scale(two), scale(np.maximum(c-b, 0)), scale(share[:,None]).T, reach))


@torch.no_grad()
def replay():
    graphs = tuple(x[:32] for x in read('val_uv'))
    torch.manual_seed(105)
    net = PathPolicy().cuda()
    data, details = rollout(net, graphs, SimpleNamespace(group='full', gamma=1., lam=.95), diagnostic=True)
    r, valid, value, actions, info = [x.cpu().numpy() for x in details]
    raw, alive, control = [x.cpu().numpy() for x in graphs]
    ix = np.cumsum(valid.ravel()).reshape(valid.shape)-1
    cache = data['weight'].cpu().numpy()
    max_feature = max_reward = 0.
    assert info.shape[-1] == 4
    for i in range(len(raw)):
        live, w, c = stable(raw[i], alive[i].copy(), control[i])
        n0 = live.sum()
        scale = c.sum((1,2))/(c>0).sum((1,2))
        initial, f = fused(c,scale), 1.
        for t in range(len(valid)):
            assert bool(valid[t,i]) == (f>0)
            if not valid[t,i]:
                assert r[t,i] == 0
                continue
            expected = np.stack([cpu_encode(a,g) for a,g in zip(w,c)])
            error = np.abs(cache[ix[t,i]]-expected).max()
            assert error < 2e-6, (t,i,error)
            max_feature = max(max_feature, error)
            assert live[actions[t,i]]
            live[actions[t,i]] = False
            live, w, c = stable(raw[i], live, control[i])
            f = fused(c,scale)/initial
            max_reward = max(max_reward, abs(r[t,i]+f/n0))
        assert f == 0
    assert max_reward < 1e-8
    advantages = np.zeros_like(r)
    for t in reversed(range(len(r))):
        target = r[t].copy()
        if t+1 < len(r):
            target += (value[t+1]+.95*advantages[t+1])*valid[t+1]
        advantages[t] = (target-value[t])*valid[t]
    np.testing.assert_allclose(data['advantage'].cpu(), advantages[valid], atol=1e-6)
    print('CPU replay:', len(raw), 'graphs,', int(valid.sum()), 'actions. GAE passed.')
    print('Maximum absolute errors for features and rewards:', max_feature, max_reward)


@torch.no_grad()
def archive(root):
    verify_baseline()
    val = read('val_uv')
    torch.backends.cuda.matmul.allow_tf32 = True
    drift = 0.
    for s in SEEDS:
        ref_cfg = json.loads((OLD/'standard'/str(s)/'config.json').read_text())
        torch.manual_seed(s)
        base = ActorCritic(32)
        assert digest(base.actor) == ref_cfg['initial_actor']
        torch.manual_seed(s)
        net = PathPolicy()
        init = digest(net.actor)
        for k, x in base.state_dict().items():
            assert torch.equal(x, net.state_dict()[k]), k
        assert not net.actor.path_mix.any()
        net.cuda().eval()
        for group in GROUPS:
            folder = root/group/str(s)
            cfg = json.loads((folder/'config.json').read_text())
            for k in ref_cfg.keys()-{'out','group','parameters','gpu','initial_actor'}:
                assert cfg[k] == ref_cfg[k], k
            assert cfg['parameters'] == sum(p.numel() for p in net.actor.parameters()) == 11061
            assert cfg['critic_parameters'] == 1217 and cfg['privileged'] is None
            assert cfg['initial_actor'] == init
            history = list(map(json.loads, (folder/'train.jsonl').read_text().splitlines()))
            for tag, row in [('best',min(history,key=lambda r:r['rcf'])), ('last',history[-1])]:
                ck = torch.load(folder/(tag+'.pt'), map_location='cpu', weights_only=True)
                assert ck['metrics'] == row and ck['config'] == cfg
                net.actor.load_state_dict(ck['model'])
                net.critic.load_state_dict(ck['critic'])
                used = [bool(v.any()) for v in net.actor.path_mix.split((32,32,32,1,1),1)]
                assert used == [True, group!='direct', group=='full', group!='direct', group=='full']
                score = evaluate(net.actor, val, group).mean()
                assert np.isfinite(score)
                drift = max(drift, abs(score-row['rcf']))
    assert drift < 1e-6
    print('Verified shared initialization, PPO parameters, active branches and 18 checkpoints. Max validation drift:', drift)
    files = [*HERE.glob('*.py'), ROOT/'m2/exp02_multiscale_paths/path_actor.py', OLD/'sha256.json']
    for s in SEEDS:
        files.extend((OLD/'standard'/str(s)/f) for f in ('config.json','train.jsonl'))
    dest = root/'sha256.json'
    files.extend(f for f in root.rglob('*') if f.suffix in ('.pt','.csv','.jsonl','.json','.png') and f != dest)
    manifest = {str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
    if dest.exists():
        assert json.loads(dest.read_text()) == manifest
    else:
        dest.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print('Experiment hashes:', len(manifest))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    p.add_argument('--replay-only', action='store_true')
    args = p.parse_args()
    replay()
    if not args.replay_only:
        archive(args.root)
