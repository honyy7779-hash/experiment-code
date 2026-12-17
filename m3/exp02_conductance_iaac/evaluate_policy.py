"""Evaluate saved actors alone on the previous benchmark and independent GMM graphs."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from asymmetric import PREV, Environment, generate
from benchmark import benchmarks, validate_trace, evaluate_sparse, load_compact
from probe import SEEDS, COSTS
from signals import features


@torch.no_grad()
def function_area(actor, graphs, cost):
    # Record pre-action states. Compute communication only after the policy finishes.
    env = Environment(*graphs, cost)
    rows = []
    for _ in range(env.edges.shape[-1]):
        valid = env.rank > 1
        if not valid.any():
            break
        edges = env.edges
        action = actor(edges, env.info(), env.weight).argmax(1)
        price, reward = env.step(action)
        rows.append((edges, valid, price, reward))
    edges, valid, price, reward = map(torch.stack, zip(*rows))
    t, i = valid.nonzero(as_tuple=True)
    f = torch.zeros_like(price)
    f[t, i] = features(edges[t, i], i, env.size).flatten()
    # F after the final valid action is zero, including the longest trajectory.
    area = (f[1:] * price[:-1]).sum(0)
    assert torch.isfinite(area).all() and (f[1:] <= f[:-1] + 1.e-5).all()
    return torch.stack((-reward.sum(0), area), 1).cpu().numpy()


def compare(root):
    ref = {}
    with (PREV / "runs/scores.csv").open() as file:
        for r in csv.DictReader(file):
            if r["algorithm"] == "ppo" and r["checkpoint"] in ("best", "last"):
                key = (r["checkpoint"], r["cost"], int(r["seed"]), r["dataset"], int(r["nodes"]), int(r["graph"]))
                ref[key] = [float(r[k]) for k in ("audc", "cstar")]
    models = {}
    for cost in COSTS:
        for seed in SEEDS:
            for label in ("best", "last"):
                file = root / "f_only" / str(seed) / cost / (label + ".pt")
                actor, which, rec = load_compact(file)
                assert which == cost and sum(p.numel() for p in actor.parameters()) == 7925
                key = (cost, seed, rec["update"])
                models.setdefault(key, (actor, []))[1].append(label)
    with (root / "paired.csv").open("x", newline="") as file:
        w = csv.writer(file)
        w.writerow(["checkpoint", "cost", "seed", "suite", "dataset", "nodes", "graph", "update",
                    "ppo_audc", "ppo_cstar", "f_audc", "f_cstar"])
        for suite, n, ids, pairs in benchmarks():
            for (cost, seed, u), (net, labels) in models.items():
                scores, trace = evaluate_sparse(net, pairs, n, cost, b=len(ids))
                validate_trace(trace, n)
                for (name, i), val in zip(ids, scores.tolist()):
                    for label in labels:
                        old = ref.pop((label, cost, seed, name, n, i))
                        w.writerow([label, cost, seed, suite, name, n, i, u, *old, *val])
            file.flush()
            print(suite, n, flush=True)
    assert not ref
    with (root / "functional.csv").open("x", newline="") as file:
        w = csv.writer(file)
        w.writerow(["cost", "seed", "graph", "ppo_audc", "ppo_function", "f_audc", "f_function"])
        for cost in COSTS:
            gen = torch.Generator(device="cuda").manual_seed(893131)
            graphs = generate(512, 50, low=30, k=None if cost == "unit" else 6., generator=gen)
            for seed in SEEDS:
                rows = []
                for folder in (PREV / "runs/ppo", root / "f_only"):
                    net, _, _ = load_compact(folder / str(seed) / cost / "best.pt")
                    rows.append(function_area(net, graphs, cost))
                for j, vals in enumerate(np.concatenate(rows, axis=1)):
                    w.writerow([cost, seed, j, *vals])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    compare(p.parse_args().root)
