"""Frozen-policy Monte Carlo value prediction with paired input ablations."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from asymmetric import PREV, Standard, generate, sample
from signals import NAMES

SEEDS = [2026, 2027, 2028]
COSTS = ["degree", "unit"]
GROUPS = ["base", "F"] + ["F+" + name for name in NAMES[1:]]
SPLITS = [(4096, 924601), (1024, 924602), (2048, 924603)]


@torch.no_grad()
def dataset(net, cost, count, graph_seed, actor_seed):
    # Independent graph RNG: identical raw graphs across all three policies.
    generator = torch.Generator(device="cuda").manual_seed(graph_seed)
    torch.manual_seed(actor_seed + graph_seed)
    rows = []
    for j in range(0, count, 512):
        graphs = generate(min(512, count-j), 50, low=30, k=None if cost == "unit" else 6.,
                          generator=generator)
        data, pooled, x, reward, valid, t, i = sample(net, graphs, cost, full=True)
        ret = reward.flip(0).cumsum(0).flip(0)[t, i]
        assert torch.isfinite(x).all() and (x[t == 0, 0] == 1).all()
        assert (x[:, 0] <= 1.00001).all() and (x >= 0).all()
        rows.append((torch.cat((pooled, data["info"], x), 1), ret, i+j))
    xs, ys, ids = map(torch.cat, zip(*rows))
    return xs, ys, ids, count


class Heads(nn.Module):
    """Independent 32-unit tanh value regressors, batched over six feature sets."""
    def __init__(self):
        super().__init__()
        mask = torch.ones(len(GROUPS), 1, 41, device="cuda")
        mask[:, :, 36:] = 0
        mask[1:, :, 36] = 1
        for k in range(2, len(GROUPS)):
            mask[k, :, 35+k] = 1
        self.register_buffer("mask", mask)
        first = nn.Linear(36, 32)
        second = nn.Linear(32, 1)
        def copies(t):
            return nn.Parameter(t.detach().cuda().unsqueeze(0).repeat(len(GROUPS), 1, 1))
        self.w = copies(nn.functional.pad(first.weight, (0, 5)).t())
        self.b = copies(first.bias[None])
        self.v = copies(second.weight.t())
        self.c = copies(second.bias[None])

    def forward(self, x):
        h = torch.bmm(self.mask * x[None], self.w) + self.b
        return (torch.bmm(h.tanh(), self.v) + self.c).squeeze(2)


def episode_mse(err, ids, n):
    sums = err.new_zeros(len(GROUPS), n).scatter_add_(1, ids.expand_as(err), err.square())
    lengths = torch.bincount(ids, minlength=n)
    return sums / lengths.clamp_min(1), lengths


def fit(net, cost, seed, path, ckpt, epochs):
    train, val, test = [dataset(net, cost, n, s, seed) for n, s in SPLITS]
    x, y, ids, n = train
    xm, xs = x.mean(0), x.std(0).clamp_min(1.e-6)
    ym, ys = y.mean(), y.std()
    x, y = (x-xm)/xs, (y-ym)/ys
    torch.manual_seed(31000 + seed)
    model = Heads()
    opt = torch.optim.Adam(model.parameters(), lr=.003, fused=True)
    best = torch.full((len(GROUPS),), torch.inf, device="cuda")
    chosen = torch.zeros_like(best, dtype=torch.long)
    weights = {k: v.detach().clone() for k, v in model.named_parameters()}
    history = []
    for epoch in range(1, epochs+1):
        for idx in torch.randperm(len(x), device="cuda").split(1024):
            pred = model(x[idx])
            loss = (pred-y[idx]).square().mean(1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            vx, vy, vi, vn = val
            err = model((vx-xm)/xs)*ys+ym-vy
            per, count = episode_mse(err, vi, vn)
            score = per.sum(1) / (count > 0).sum()
            history.append(score)
            better = score < best
            chosen[better] = epoch
            best = torch.minimum(best, score)
            for k, param in model.named_parameters():
                weights[k] = torch.where(better[:, None, None], param, weights[k])
    with torch.no_grad():
        model.load_state_dict(dict(weights, mask=model.mask))
        tx, ty, ti, tn = test
        pred = model((tx-xm)/xs)*ys+ym
        per, count = episode_mse(pred-ty, ti, tn)
        assert torch.isfinite(per).all()
        tag = cost + "_" + str(seed)
        np.savez_compressed(path / (tag + ".npz"), groups=GROUPS, mse=per.cpu().numpy(),
                            steps=count.cpu().numpy(), y=ty.cpu().numpy(), ids=ti.cpu().numpy(),
                            estimates=pred.cpu().numpy(), validation=torch.stack(history).cpu().numpy(),
                            epochs=chosen.cpu().numpy(), sizes=[len(z[0]) for z in (train, val, test)])
        torch.save(dict(groups=GROUPS, state=model.state_dict(), xm=xm, xs=xs, ym=ym, ys=ys,
                        source_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest()), path / (tag + ".pt"))
        print(tag, "selected epochs", chosen.tolist(), "test MSE", per[:,count>0].mean(1).tolist(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path, default=Path("runs/probe"))
    p.add_argument("--epochs", type=int, default=60)
    args = p.parse_args()
    path = args.path
    path.mkdir(parents=True, exist_ok=False)
    for cost in COSTS:
        for seed in SEEDS:
            ckpt = PREV / "runs/ppo" / str(seed) / cost / "best.pt"
            net = Standard(32).cuda().eval().requires_grad_(False)
            state = torch.load(ckpt, weights_only=True, map_location="cpu")
            net.actor.load_state_dict(state["model"])
            fit(net, cost, seed, path, ckpt, args.epochs)
            assert all(torch.equal(v.cpu(), state["model"][k]) for k, v in net.actor.state_dict().items())


if __name__ == "__main__":
    main()
