"""Independent small-graph oracles only. The training and scoring paths use CUDA."""
import itertools

import numpy as np
import pytest
from scipy.special import lambertw
import torch

from md.env import Environment, evaluate, measures
from md.graphs import cascade, conditional_kappa, generate
from md.learner import multistep, Replay, Learner, collect
from md.model import MultiDismantler

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def reference(edges, alive):
    # BFS on induced subgraphs. Split blocks until connected in both layers.
    parts = [set(np.flatnonzero(alive))] if alive.any() else []
    for index, layer in enumerate(itertools.cycle(edges)):
        new = []
        for part in parts:
            todo = part.copy()
            while todo:
                stack = [todo.pop()]
                found = set(stack)
                while stack:
                    v = stack.pop()
                    add = set(np.flatnonzero(layer[v])) & todo
                    todo -= add
                    found |= add
                    stack.extend(add)
                new.append(found)
        if index and len(new) == len(parts):
            break
        parts = new
    labels = np.full(len(alive), -1, dtype=int)
    for part in parts:
        labels[list(part)] = min(part)
    keep = (labels[:, None] == labels) & alive
    return edges & keep, max(map(len, parts), default=0), labels


@pytest.mark.parametrize("n", [1, 7, 32, 50, 129, 301, 1024])
def test_cascade(n):
    rng = np.random.default_rng(25+n)
    b = 128 if n <= 50 else 5
    prob = rng.uniform(.3, 6, (b, 2, 1, 1))/n
    a = np.triu(rng.random((b, 2, n, n)) < prob, 1)
    a = a | a.swapaxes(-1, -2)
    alive = rng.random((b, n)) > .2
    alive[0] = False
    expected = [reference(*pair) for pair in zip(a, alive)]
    out = cascade(torch.tensor(a, device="cuda"), torch.tensor(alive, device="cuda"))
    for result, correct in zip(out, zip(*expected)):
        np.testing.assert_array_equal(result.cpu().numpy(), np.stack(correct))
    assert torch.equal(out[0], cascade(out[0], torch.tensor(alive, device="cuda"))[0])


def test_copula_and_generator():
    rng = np.random.default_rng(2)
    u, v = rng.uniform(1e-8, 1-1e-8, (2, 10000))
    phi = -np.log(u)
    a = .25
    z = np.exp(-phi)*phi**(-a)*v
    y = a*lambertw(z**(-1/a)/a).real
    expected = np.exp(-(y**1.25 - phi**1.25)**.8)
    actual = conditional_kappa(torch.tensor(u, device="cuda"), torch.tensor(v, device="cuda"), .2)
    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=1e-10)
    for kind in ("er", "gmm"):
        graph, alive = generate(64, 50, low=30, kind=kind)
        assert graph.is_cuda and alive.is_cuda
        assert not graph.diagonal(dim1=-2, dim2=-1).any()
        assert torch.equal(graph, graph.transpose(-1, -2))
        assert not (graph & ~alive[:, None, :, None]).any()


def test_metric_threshold_and_rewards():
    ranks = torch.tensor([[9, 1], [6, 1], [3, 1], [1, 1]], device="cuda")
    costs = torch.tensor([[.1, 0], [.1, 0], [.1, 0]], device="cuda")
    torch.testing.assert_close(measures(ranks, costs),
                               torch.tensor([[1/9, .2], [0., 0.]], device="cuda"))
    r = torch.arange(1, 8, device="cuda").view(-1, 1)
    assert multistep(r).flatten().tolist() == [15, 20, 25, 22, 18, 13, 7]


@pytest.mark.parametrize("cost", ["unit", "degree"])
def test_removal_traces(cost):
    raw, alive = generate(20, 32, low=20, generator=torch.Generator(device="cuda").manual_seed(84))
    scores, trace = evaluate(None, (raw, alive), cost, "hda", details=True)
    for i, (a, v) in enumerate(zip(raw.cpu().numpy(), alive.cpu().numpy())):
        pruned, first, _ = reference(a, v)
        assert trace["ranks"][0, i] == first
        price = 1/v.sum() if cost == "unit" else None
        area = threshold = 0.
        old = first
        for t, action in enumerate(trace["actions"][:, i].tolist()):
            if action == -1:
                assert old <= 1
                assert trace["costs"][t, i] == 0
                continue
            assert pruned[:, action].any() and v[action]
            if cost == "degree":
                price = (a[:, action].sum(1)/a.sum((1, 2))).mean()
            v[action] = False
            pruned, curr, _ = reference(a, v)
            assert trace["ranks"][t+1, i] == curr
            area += price*curr/first
            if old*old > first:
                threshold += price
            old = curr
        assert old <= 1
        np.testing.assert_allclose(scores[i].cpu(), [area, threshold], atol=1e-6)


def test_model_and_reconstruction():
    torch.manual_seed(1)
    net = MultiDismantler(16).cuda()
    env = Environment(*generate(12, 32))
    e, info = env.edges, env.info()
    q, recon = net(e, info, reconstruct=True)
    assert torch.isfinite(recon) and recon > 0
    assert torch.equal(q.isfinite(), e[:, 0].any(-1))
    perm = torch.randperm(32, device="cuda")
    torch.testing.assert_close(q[:, perm], net(e[:, :, perm][:, :, :, perm], info))
    torch.testing.assert_close(q, net(e.flip(1), info[:, [0, 2, 1, 3]]))
    torch.testing.assert_close(q, net(torch.nn.functional.pad(e, (0, 5, 0, 5)), info)[:, :32])
    (q.masked_fill(~q.isfinite(), 0).mean()+.001*recon).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("cost", ["unit", "degree"])
def test_training_graph_and_replay(cost):
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(345)
        net = MultiDismantler(16).cuda()
        replay = Replay(1024, cost)
        learner = Learner(net, replay, 32, 1e-4)
        for _ in range(4):
            collect(net, replay, 28, 1., cost)
        assert replay.length == 1024
        data = replay.data
        assert torch.equal(data["done"], ~data["future"].any((1, 2, 3)))
        assert (data["reward"] < 0).all()
        for _ in range(4):
            learner.step()
        before = [p.detach().clone() for p in net.parameters()]
        learner.step()
        assert learner.stats.isfinite().all()
        assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
        assert all(state["step"].item() == 5 for state in learner.opt.state.values())
        assert any(not torch.equal(a, b) for a, b in zip(learner.target.parameters(), net.parameters()))


@pytest.mark.parametrize("cost", ["unit", "degree"])
def test_sparse_states_and_scores(cost):
    from md.sparse import SparseGraph, as_pairs, evaluate_sparse
    torch.manual_seed(21)
    net = MultiDismantler().cuda().eval()
    a, alive = generate(17, 48)
    env = Environment(a, alive, cost)
    pairs = as_pairs(a)
    graph = SparseGraph(pairs, len(a), 48)
    for _ in range(15):
        assert torch.equal(graph.rank, env.rank)
        torch.testing.assert_close(graph.deg, env.edges.sum(-1).float())
        with torch.no_grad():
            sparse_q = net.score(graph.deg, env.info(), env.weight, graph.aggregate)
            scores = net(env.edges, env.info(), env.weight)
            torch.testing.assert_close(sparse_q, scores, atol=2e-6, rtol=1e-4)
        action = scores.argmax(-1)
        graph.remove(action, env.rank > 1)
        env.step(action)
    expected, expected_trace = evaluate(None, (a, alive), cost, "hda", details=True)
    result, trace = evaluate_sparse(None, pairs, 48, cost, "hda", b=len(a))
    torch.testing.assert_close(expected, result)
    for key, x in expected_trace.items():
        torch.testing.assert_close(x, trace[key][:len(x)])


def test_paper_edge_cost():
    from md.sparse import edge_costs
    # Two graphs. A shared edge within a layer is charged only once.
    pairs = torch.tensor([[0, 0, 1, 0, 1], [0, 1, 0, 3, 4], [1, 2, 1, 4, 5]], device="cuda")
    actions = torch.tensor([[0, 2], [1, -1]], device="cuda")
    costs = edge_costs(pairs, 3, actions)
    torch.testing.assert_close(costs, torch.tensor([[2/3, .5], [1/3, 0.]], device="cuda"))


def test_checkpoints():
    from parameters import counts
    assert sum(counts(MultiDismantler(64))) == 31205
    assert sum(counts(MultiDismantler())) == 7925


def test_sparse_compaction_and_original_ids():
    from md.sparse import evaluate_sparse
    # Many isolates and one shared edge. Surviving vertices must keep original IDs.
    pairs = torch.tensor([[0, 1], [12, 12], [2047, 2047]], device="cuda")
    for policy in ("hda", "random"):
        val, tr = evaluate_sparse(None, pairs, 2048, "unit", policy)
        assert tr["actions"][0].item() in (12, 2047)
        assert (tr["actions"][1:] == -1).all()
        torch.testing.assert_close(val, torch.tensor([[1/4096, 1/2048]], device="cuda"))


def test_sparse_degenerate_graph():
    from md.sparse import evaluate_sparse, edge_costs
    pairs = torch.empty((3, 0), dtype=torch.long, device="cuda")
    val, trace = evaluate_sparse(None, pairs, 5, "degree", "hda")
    assert trace["ranks"].tolist() == [[1]]
    assert edge_costs(pairs, 5, trace["actions"]).shape == (0, 1)
    assert not val.any()
