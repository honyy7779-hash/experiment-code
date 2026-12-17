import hashlib
import json
import numpy as np
import torch
from asymmetric import ActorCritic, Standard, PREV, sample, generate
from signals import electrical, features
from probe import Heads, SEEDS, COSTS
from pathlib import Path


def test_series_parallel_disconnected():
    # First duplex: both layers a three-node path plus one isolate.
    e = torch.zeros(4, 2, 4, 4, dtype=torch.bool)
    e[0, :, 0, 1] = e[0, :, 1, 2] = True
    e[1] = e[0]
    e[1, 1, 0, 2] = True
    e[2, :, 0, 1] = True
    e = e | e.mT
    c = electrical(e)
    assert torch.allclose(c[0, :, 0, 2], torch.full((2,), .5, dtype=torch.double))
    assert abs(c[1, 1, 0, 2]-1.5) < 1.e-10
    assert c[..., 3].eq(0).all()
    idx = torch.tensor([0, 2, 0, 2])
    size = torch.tensor([4., 4., 4.])
    v = features(e, idx, size, full=True, chunk=3)
    torch.testing.assert_close(v[0], torch.tensor([1., 2.5/6, 2.5/6, 0., .5]))
    torch.testing.assert_close(v[2], torch.tensor([.4, 1/6, 1/6, 0., 1/6]))
    assert v[1, 3] > 0 and v[3].eq(0).all()


def test_mask():
    h = Heads()
    assert [x.nonzero().flatten().tolist() for x in h.mask[:, 0, 36:]] == [
        [], [0], [0,1], [0,2], [0,3], [0,4]]


@torch.no_grad()
def test_isolation_and_solver():
    for cost in COSTS:
        torch.manual_seed(61)
        std = Standard(32).cuda()
        torch.manual_seed(61)
        net = ActorCritic(32).cuda()
        graphs = generate(64, 50, low=30, k=None if cost=="unit" else 6.)
        d, pooled, x, reward, valid, t, i = sample(net, graphs, cost, True)
        # Compare raw per-pair conductance with an independent CPU pseudoinverse.
        e = d["edges"][::53]
        c = electrical(e).cpu().numpy()
        a = e.cpu().numpy().astype(float)
        lap = np.eye(50)*a.sum(-1)[..., None] - a
        pinv = np.linalg.pinv(lap, hermitian=True, rcond=1.e-10)
        diag = pinv.diagonal(axis1=-2, axis2=-1)
        r = diag[...,None] + diag[...,None,:] - 2*pinv
        connected = (np.eye(50) - lap @ pinv) > .0001
        valid_pair = connected & ~np.eye(50,dtype=bool)
        ref = np.divide(1., r, out=np.zeros_like(r), where=valid_pair)
        np.testing.assert_allclose(c, ref, atol=1.e-8)
        torch.testing.assert_close(x[:, :1], features(d["edges"], i, graphs[1].sum(1)))
        args = d["edges"], d["info"], d.get("weight")
        l0, v0, _ = std(*args)
        l1, v1, _ = net(args[0], torch.cat([args[1], x[:, :1]], 1), args[2])
        torch.testing.assert_close(l0, l1, rtol=0, atol=0)
        torch.testing.assert_close(v0, v1)
        net.critic[0].weight[:, -1] = 1.
        l2, v2, _ = net(args[0], torch.cat([args[1], x[:, :1]], 1), args[2])
        l3, v3, _ = net(args[0], torch.cat([args[1], 0*x[:, :1]], 1), args[2])
        assert torch.equal(l2, l3) and not torch.equal(v2, v3)
        torch.testing.assert_close(net.critic(torch.cat([pooled,args[1],x[:, :1]],1)).flatten(),v2)


def test_archive():
    root = Path(__file__).parent / "runs"
    for cost in COSTS:
        for seed in SEEDS:
            folder = root / "f_only" / str(seed) / cost
            logs = list(map(json.loads, (folder/"train.jsonl").read_text().splitlines()))
            assert [l["update"] for l in logs] == [250,500,1000,1500,2000,2500]
            ref = PREV / "runs/ppo" / str(seed) / cost / "best.pt"
            data = torch.load(root / "probe" / f"{cost}_{seed}.pt", map_location="cpu", weights_only=True)
            assert data["source_sha256"] == hashlib.sha256(ref.read_bytes()).hexdigest()
            cfg = torch.load(ref, weights_only=True, map_location="cpu")["config"]
            for tag, row in [("best",min(logs,key=lambda r:r["val_audc"])),("last",logs[-1])]:
                ck = torch.load(folder / (tag+".pt"), map_location="cpu", weights_only=True)
                assert all(ck["config"][k] == v for k,v in cfg.items() if k not in ("out","critic_parameters"))
                net = ActorCritic(32)
                net.actor.load_state_dict(ck["model"])
                net.critic.load_state_dict(ck["critic"])
                assert ck["metrics"] == row and ck["critic"]["0.weight"][:, -1].norm() > 0
