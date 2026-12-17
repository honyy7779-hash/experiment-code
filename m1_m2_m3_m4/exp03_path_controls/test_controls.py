"""Numerical tests for the C/D masks, the capacity model and encoder-only unit weights."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_policy import (GROUPS, ACTIVE, ActorCritic, ControlEnv, Communication,
                            make_policy, read, LocalInputs)
from train_controls import rollout
from verify_paths import stable, fused
from test_paths import reference

BLOCKS = {'C':(1,1,0,0,0), 'D':(1,0,0,1,0), 'H':(1,1,0,1,0)}


def independent(w, group):
    if group == 'H':
        w = (w>0).astype(float)
    two, relay = reference(w)
    peak = max(1, (w>0).sum(1).max())
    two *= peak/max(1., two.sum(1).max())
    relay *= peak/max(1., relay.max())
    return np.vstack((w, two*(group!='D'), np.zeros_like(w),
                      relay*(group!='C'), np.zeros(len(w))))


def test_h_true_reward():
    # Same binary graph, different physical edge weights. The encoder must agree.
    edges = torch.zeros(2,2,4,4,dtype=torch.bool)
    edges[:,:,0,1] = edges[:,:,1,0] = edges[:,:,2,3] = edges[:,:,3,2] = True
    control = edges[:,0].double()
    control[0,0,1] = control[0,1,0] = 9.
    graphs = edges, torch.ones(2,4,dtype=torch.bool), control
    env = ControlEnv(graphs, 'H')
    oracle = Communication(*graphs)
    inputs = env.observation()
    assert torch.equal(inputs[0], inputs[1])
    action = torch.tensor([0,0])
    reward = env.step(action)
    torch.testing.assert_close(reward, oracle.step(action), rtol=0, atol=0)
    np.testing.assert_allclose(reward.numpy(), [-7/136, -1/8], atol=1e-12, rtol=0)
    assert torch.equal(env.weights, control)


def test_changed_weights():
    # Diamond plus a direct edge gives competing relays and a nonzero denominator.
    edges = torch.zeros(2,2,5,5,dtype=torch.bool)
    for i,j in [(0,1),(1,2),(2,3),(3,0),(0,2)]:
        edges[:,:,i,j] = edges[:,:,j,i] = True
    w = edges[:,0].double()
    w[1,1,2] = w[1,2,1] = .4
    w[1,0,1] = w[1,1,0] = .8
    for group in BLOCKS:
        features = LocalInputs(edges, w, group)
        x = features(edges)
        assert torch.equal(x[0],x[1]) == (group=='H')
        assert torch.equal(x[0,1],x[1,1])
        for i in range(2):
            np.testing.assert_allclose(x[i,0], independent(w[i].numpy(),group), atol=1e-6)
        mask = edges.clone()
        mask[:,:,1,:] = mask[:,:,:,1] = False
        candidate = features(mask)
        assert not candidate[...,1].any()
        torch.testing.assert_close(candidate, LocalInputs(mask,w,group)(mask))


def test_training_contract():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('The original training graph pool requires CUDA')
    graphs = tuple(t[:32] for t in read('val_uv'))
    torch.manual_seed(2026)
    base = ActorCritic(32).cuda()
    for group in GROUPS:
        torch.manual_seed(2026)
        net = make_policy(group).cuda()
        env = ControlEnv(graphs, group)
        assert env.info().size(1)==4 and net.critic[0].in_features==36
        with torch.no_grad():
            result = net(env.edges, env.info(), env.observation(), True)
            expected = base(env.edges, env.info(), None, True)
            for x,y in zip(result,expected):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
        data = rollout(net, graphs, SimpleNamespace(group=group,gamma=1.,lam=.95))
        assert ('weight' in data) == (group!='G')
        logits, _, _ = net(data['edges'], data['info'], data.get('weight'))
        lp = logits.log_softmax(1).gather(1,data['action'][:,None]).flatten()
        torch.testing.assert_close(lp, data['old_logp'],rtol=1e-5,atol=1e-5)
        (-lp.mean()).backward()
        if group=='G':
            assert net.actor.expand[-1].weight.grad.norm() > 0
            assert sum(p.numel() for p in net.actor.parameters()) == ACTIVE['E']
        else:
            pieces = net.actor.path_mix.grad.split((32,32,32,1,1),1)
            assert tuple(int(p.norm()>0) for p in pieces)==BLOCKS[group]
            assert 7925+sum(p.numel() for p in pieces if p.norm()>0)==ACTIVE[group]
        print(group,'matched original initialization and replayed',len(lp),'log probabilities')


@torch.no_grad()
def replay():
    # At identical initialization and RNG all four sample exactly the same trajectory.
    # A single independent CPU replay can therefore check all four treatments.
    graphs = tuple(t[:32] for t in read('val_uv'))
    stored = {}
    for group in GROUPS:
        torch.manual_seed(105)
        net = make_policy(group).cuda()
        data, details = rollout(net, graphs, SimpleNamespace(group=group,gamma=1.,lam=.95),True)
        if group == 'C':
            shared = details
        for a,b in zip(details,shared):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        if group != 'G':
            stored[group] = data['weight'].cpu().numpy()
    r, valid, _, actions, info = [a.cpu().numpy() for a in shared]
    raw, alive, control = [t.cpu().numpy() for t in graphs]
    idx = np.cumsum(valid.ravel()).reshape(valid.shape)-1
    max_errors = {g:0. for g in stored}
    reward_error = 0.
    for i in range(len(raw)):
        live,w,c = stable(raw[i],alive[i].copy(),control[i])
        n0 = live.sum()
        scale = c.sum((1,2))/(c>0).sum((1,2))
        start, f = fused(c,scale), 1.
        for t in range(len(valid)):
            assert bool(valid[t,i]) == (f>0)
            if not valid[t,i]:
                assert r[t,i] == 0
                continue
            for group,cache in stored.items():
                expected = np.stack([independent(layer,group) for layer in w])
                error = np.abs(cache[idx[t,i]]-expected).max()
                assert error < 2e-6, (group,i,t,error)
                max_errors[group] = max(max_errors[group],error)
            assert live[actions[t,i]]
            live[actions[t,i]] = False
            live,w,c = stable(raw[i],live,control[i])
            f = fused(c,scale)/start
            reward_error = max(reward_error, abs(r[t,i]+f/n0))
        assert f==0
    assert info.shape[-1]==4 and reward_error<1e-8
    print('Independent CPU replay for C/D/G/H:',len(raw),'episodes,',int(valid.sum()),'shared actions')
    print('Max feature errors:',max_errors,'max true reward error:',reward_error)


if __name__ == '__main__':
    test_h_true_reward()
    test_changed_weights()
    test_training_contract()
    replay()
