from pathlib import Path

import numpy as np
import pytest
import torch

from md.env import Environment, evaluate
from md.graphs import generate, control_layer, cascade
from md.model import MultiDismantler


def duplex(n, c, d):
    a = torch.zeros(1, 2, n, n, device="cuda")
    for layer, pairs in enumerate((c, d)):
        for i, j in pairs:
            a[0, layer, i, j] = a[0, layer, j, i] = 1.
    return a, torch.ones(1, n, device="cuda", dtype=torch.bool)


def test_chain():
    # Losing 0 isolates 1 in C, then 2 in D, then 3 in C.
    g = duplex(6, [(0,1),(2,3),(2,4),(4,5)], [(0,4),(1,2),(3,4),(4,5)])
    env = Environment(*g)
    assert env.rank.item() == 2
    assert env.alive.all()
    env.step(torch.tensor([0], device="cuda"))
    assert env.alive.tolist() == [[False]*4+[True]*2]
    assert env.edges.sum().item() == 4


def test_distinct_components_keep_links():
    g = duplex(4, [(0,1),(1,2),(2,3)], [(0,1),(2,3)])
    env = Environment(*g)
    assert env.rank.item() == 2
    assert torch.equal(env.edges, g[0])
    assert env.alive.all()


def test_parameters():
    root = Path(__file__).resolve().parents[1]
    assert (root/'md/model.py').read_bytes() == (root.parents[1]/'MultiDismantler/md/model.py').read_bytes()
    assert sum(p.numel() for p in MultiDismantler().parameters()) == 7925


def test_radius_and_weights():
    xy = torch.tensor([[[0., 0.], [.5, 0.], [0., 1.], [0., 0.]]])
    a = control_layer(xy, torch.ones(1,1))
    assert a[0,0].tolist() == pytest.approx([0., .8, .5, 1.])
    assert a[0,1,2] == 0
    assert torch.equal(a, a.transpose(1,2))


@pytest.mark.parametrize("kind", ["er", "ba"])
@pytest.mark.parametrize("k", [None, 6.])
def test_sampler(kind, k):
    seed = torch.Generator(device="cuda").manual_seed(341)
    raw, alive, meta = generate(256, 50, kind=kind, low=30, k=k, generator=seed, metadata=True)
    assert torch.equal(raw, raw.transpose(-1, -2))
    assert not raw.diagonal(dim1=2, dim2=3).any()
    assert not (raw.bool() & ~alive[:,None,:,None]).any()
    assert torch.equal(raw[:,1], raw[:,1].bool().float())
    assert torch.all((raw[:,0] == 0) | ((raw[:,0] >= .5) & (raw[:,0] <= 1)))
    size = alive.sum(-1)
    c_mean = raw[:,0].bool().sum((1,2)) / size
    assert (c_mean - meta['target'][:,0]).mean().abs() < .3
    if kind == 'ba':
        m = (meta['target'][:,1]/2).round().long()
        assert torch.equal(raw[:,1].sum((1,2)), 2*m*(size-m))
        older = raw[:,1].tril(-1).sum(-1)
        idx = torch.arange(50, device='cuda')
        expected = torch.where(idx > m[:,None], m[:,None], (idx > 0).long())
        assert torch.equal(older, expected * alive)
    else:
        assert (raw[:,1].sum((1,2)) / size - meta['target'][:,1]).mean().abs() < .3
    assert torch.equal(raw, generate(256, 50, kind=kind, low=30, k=k,
                                     generator=seed.manual_seed(341))[0])


def cpu_state(a, alive):
    # Independent simultaneous peeling and recursive two-colour BFS.
    live = set(np.flatnonzero(alive))
    adj = [[set(np.flatnonzero(row)) for row in layer] for layer in a]
    while live:
        lost = {i for i in live if not all(layer[i] & live for layer in adj)}
        if not lost:
            break
        live -= lost

    def largest(vertices):
        if len(vertices) <= 1:
            return len(vertices)
        for layer in adj:
            component = {next(iter(vertices))}
            todo = list(component)
            while todo:
                add = (layer[todo.pop()] & vertices) - component
                component.update(add)
                todo.extend(add)
            if component != vertices:
                return max(largest(component), largest(vertices-component))
        return len(vertices)

    return np.isin(np.arange(len(alive)), list(live)), largest(live)


@pytest.mark.parametrize("kind", ["er", "ba"])
@pytest.mark.parametrize("cost", ["unit", "degree"])
def test_independent_traces(kind, cost):
    raw, alive = generate(16, 50, low=30, k=None, kind=kind,
                          generator=torch.Generator(device="cuda").manual_seed(531))
    scores, trace = evaluate(None, (raw, alive), cost, "hda", details=True)
    tr = {k: v.cpu().numpy() for k,v in trace.items()}
    for j, (a, v) in enumerate(zip(raw.cpu().numpy(), alive.cpu().numpy())):
        size = v.sum()
        d = (a>0).sum(-1)
        prices = (d / np.maximum(d.sum(-1, keepdims=True), 1)).mean(0)
        v, first = cpu_state(a, v)
        assert tr['ranks'][0,j] == first and tr['live'][0,j] == v.sum()
        old = first
        area = cs = 0.
        for t,i in enumerate(tr['actions'][:,j]):
            if i < 0:
                assert old <= 1 and tr['costs'][t,j] == 0
                continue
            assert old > 1 and v[i]
            v[i] = False
            v, rank = cpu_state(a, v)
            price = 1/size if cost == 'unit' else prices[i]
            assert tr['ranks'][t+1,j] == rank and tr['live'][t+1,j] == v.sum()
            assert tr['costs'][t,j] == pytest.approx(price)
            area += price*rank/first
            cs += price*(old*old > first)
            old = rank
        assert old <= 1
        np.testing.assert_allclose(scores[j].cpu(), [area,cs], atol=1e-6)


def test_terminal_and_initial_failures():
    env = Environment(*duplex(4, [(0,1),(1,2)], [(0,1),(2,3)]))
    assert env.alive.tolist() == [[True, True, False, False]]
    price, reward = env.step(torch.tensor([0], device='cuda'))
    assert price.item() == .25 and reward.item() == 0
    assert env.rank.item() == 0 and not env.alive.any()
    # No mutual pair, even though every node can remain operational.
    g = duplex(4, [(0,1),(2,3)], [(0,2),(1,3)])
    val, tr = evaluate(None, g, 'degree', 'hda', details=True)
    assert tr['live'].item() == 4 and tr['ranks'].item() == 1
    assert not val.any() and tr['actions'].numel() == 0


def test_gpu_replay_preserves_weights():
    from md.learner import Replay, collect, Learner
    with torch.cuda.stream(torch.cuda.Stream()):
        net = MultiDismantler().cuda()
        replay = Replay(2048, 'unit')
        rng = torch.Generator(device="cuda").manual_seed(22)
        count = collect(net, replay, 18, 1., 'unit', 'ba', rng)
        assert count > 0
        edges = replay.data['edges'][:count]
        assert ((edges > 0) & (edges < 1)).any()
        assert not ((edges[:,0].sum(-1)>0) ^ (edges[:,1].sum(-1)>0)).any()
        assert (replay.data['reward'][:count] <= 0).all()
        learner = Learner(net, replay, 32, 1.e-4)
        initial = net.initial.weight.detach().clone()
        for _ in range(6):
            learner.step()
        assert torch.isfinite(learner.stats).all()
        assert not torch.equal(net.initial.weight, initial)


@pytest.mark.parametrize('cost', ['unit', 'degree'])
@pytest.mark.parametrize('kind,n', [('er',32), ('ba',128), ('er',512), ('ba',1024)])
def test_sparse_equivalence(kind, n, cost):
    from md.inference import Devices
    torch.manual_seed(298)
    raw, alive = generate(4, n, kind=kind)
    net = MultiDismantler().cuda()
    env = Environment(raw,alive,cost)
    device = Devices(raw,cost)
    with torch.no_grad():
        for _ in range(10):
            assert torch.equal(device.live,env.alive)
            assert torch.equal(device.mcc.rank,env.rank)
            torch.testing.assert_close(device.info,env.info())
            torch.testing.assert_close(device.strength,env.edges.sum(-1))
            torch.testing.assert_close(device.deg,env.edges.bool().sum(-1).float())
            q1 = net(env.edges,env.info(),env.weight)
            q2 = net.score(device.strength,device.info,device.weight,device.aggregate)
            torch.testing.assert_close(q1,q2,atol=2e-6,rtol=1e-4)
            act = q1.argmax(-1)
            torch.testing.assert_close(env.step(act)[0],device.step(act))
