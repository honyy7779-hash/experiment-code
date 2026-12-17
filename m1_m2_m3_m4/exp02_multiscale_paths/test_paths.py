"""CPU circuit and symmetry checks, plus standard PPO rollout replay on CUDA."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from path_policy import ActorCritic, PathPolicy, PathEnv, read, Wedges, direct_weights, encode
from m2.exp02_multiscale_paths.path_actor import PathActor, two_hop_bound
from check import ref
from train_paths import rollout


def reference(w):
    """Independent enumeration over relays, with no cached wedge indices."""
    two = np.zeros_like(w)
    share = np.zeros(len(w))
    paths = []
    for k, row in enumerate(w):
        ix = np.flatnonzero(row)
        a = row[ix]
        z = np.outer(a, a)/(a[:, None]+a[None, :])
        np.fill_diagonal(z, 0)
        two[np.ix_(ix, ix)] += z
        paths.append((ix, z))
    b = w + two
    for k, (ix, z) in enumerate(paths):
        np.fill_diagonal(z, 0)
        share[k] = np.triu(z / np.where(z > 0, b[np.ix_(ix, ix)], 1), 1).sum()
    return two, share


def test_circuits():
    w = torch.zeros(5, 6, 6, dtype=torch.float64)
    for i, edges in enumerate([
            [(0,1,2), (1,2,3)],
            [(0,1,2), (1,2,3), (0,2,1), (0,3,4), (3,2,4)],
            [(0,1,1), (1,2,1), (2,3,1)],
            [(0,1,1), (1,2,1), (1,3,1), (2,4,1), (3,4,1)],
            []]):
        for u, v, g in edges:
            w[i,u,v] = w[i,v,u] = g
    b = two_hop_bound(w)
    c = torch.from_numpy(np.stack([ref(a) for a in w.numpy()]))
    assert b[0,0,2] == 1.2 and b[1,0,2] == 4.2
    assert b[2,0,3] == 0 and abs(c[2,0,3]-1/3) < 1e-12
    # Two length-three paths share a stem. Adding 1/3 twice would exceed C.
    assert abs(c[3,0,4]-.5) < 1e-12 and b[3,0,4] == 0
    assert (b-c).max() < 1e-12 and (w <= b).all()
    assert not b.diagonal(dim1=-2,dim2=-1).any() and not b[:,5].any()
    torch.testing.assert_close(b, b.mT)
    torch.testing.assert_close(two_hop_bound(3*w), 3*b)
    assert not two_hop_bound(w[-1]).any()
    # The cached list must drop both removed terminals and removed relays.
    index = Wedges(w)
    w[:,1] = w[:,:,1] = 0
    two, relay = index.local(w)
    torch.testing.assert_close(two+w, two_hop_bound(w))
    assert not relay[:,1].any() and not two[:,1].any()


def test_equivariance():
    torch.manual_seed(8)
    w = torch.rand(3, 2, 9, 9, dtype=torch.double).triu(1)
    w.masked_fill_(w < .57, 0)
    w[..., -1] = 0
    w = w + w.mT
    c = torch.from_numpy(np.stack([ref(a) for a in w.flatten(0,1).numpy()])).view_as(w)
    actor = PathActor()
    torch.nn.init.normal_(actor.path_mix, std=.1)
    info = torch.rand(3,4)
    def apply(w, c):
        features = encode(w, c, Wedges(w))
        return actor(w > 0, info, features, reconstruct=True)
    z, loss = apply(w, c)
    perm = torch.randperm(w.size(-1))
    q, loss2 = apply(w[...,perm,:][...,perm], c[...,perm,:][...,perm])
    torch.testing.assert_close(q, z[:,perm], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(loss, loss2)
    assert z[:, -1].isneginf().all()


def test_standard_ppo():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip("CUDA required by the original PPO trainer")
    graphs = tuple(x[:32] for x in read('val_uv'))
    torch.manual_seed(2026)
    base = ActorCritic(32).cuda()
    torch.manual_seed(2026)
    net = PathPolicy().cuda()
    assert net.critic[0].in_features == 36
    env = PathEnv(graphs)
    assert env.info().shape == (32,4)
    with torch.no_grad():
        a = base(env.edges, env.info(), None, True)
        b = net(env.edges, env.info(), env.observation(), True)
        for ref_value, new in zip(a,b):
            torch.testing.assert_close(ref_value, new, rtol=0, atol=0)
    data = rollout(net, graphs, SimpleNamespace(group='full', gamma=1., lam=.95))
    assert data['info'].size(1) == 4
    logits, _, _ = net(data['edges'], data['info'], data['weight'])
    logp = logits.log_softmax(1).gather(1, data['action'][:,None]).flatten()
    torch.testing.assert_close(logp, data['old_logp'], rtol=1e-5, atol=1e-5)
    (-logp.mean()).backward()
    norms = [float(p.norm()) for p in net.actor.path_mix.grad.split((32,32,32,1,1),1)]
    assert min(norms) > 0
    print('Replay log probabilities:', len(logp), 'gradient norms:', norms)


if __name__ == '__main__':
    test_circuits()
    test_equivariance()
    print('Circuit, shared-edge, removal, padding and permutation checks passed.')
    test_standard_ppo()
