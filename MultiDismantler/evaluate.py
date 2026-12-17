"""Score compact models, HDA and optional authors' weights on a shared GPU benchmark."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from md.checkpoints import load_compact, load_reference
from md.datasets import FAMILIES, REAL, SIZES, synthetic, real, read_edges
from md.env import measures
from md.sparse import as_pairs, edge_costs, evaluate_sparse


def benchmark(args):
    if args.edges:
        if not args.nodes:
            raise ValueError("--edges requires --nodes")
        yield "custom", args.nodes, 1, read_edges(args.edges, args.nodes, args.layers, args.base)
        return
    if args.suite in ("all", "synthetic"):
        for n in args.sizes:
            for family in FAMILIES:
                a, _ = synthetic(family, n)
                yield family, n, len(a), as_pairs(a)
    if args.suite in ("all", "real"):
        for name in args.real:
            pairs, n = real(name)
            yield name, n, 1, pairs


def validate_trace(trace, n):
    ranks, actions, costs = (trace[k] for k in ("ranks", "actions", "costs"))
    active = ranks[:-1] > 1
    ordered = actions.sort(0).values
    checks = torch.stack([
        (ranks[:-1] >= ranks[1:]).all(), (ranks[-1] <= 1).all(), (ranks >= 1).all(),
        (active == (actions >= 0)).all(), (active == (costs > 0)).all(),
        (actions < n).all(), (costs.sum(0) <= 1.00001).all(),
        ((ordered[:-1] != ordered[1:]) | (ordered[:-1] < 0)).all()])
    if not checks.all().item():
        raise ValueError(f"invalid trajectory: {checks.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/main"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path, help="upstream repo root (needed for reference)")
    parser.add_argument("--policies", nargs="+", choices=["compact", "hda", "random", "reference"],
                        default=["compact", "hda"])
    parser.add_argument("--costs", nargs="+", choices=["unit", "degree"], default=["unit", "degree"])
    parser.add_argument("--suite", choices=["all", "synthetic", "real"], default="all")
    parser.add_argument("--real", nargs="+", choices=list(REAL), default=list(REAL))
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    parser.add_argument("--edges", type=Path, help="custom text file with layer, source, destination")
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--base", type=int, choices=[0, 1], default=1)
    parser.add_argument("--layers", type=int, nargs=2, default=(1, 2))
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if "reference" in args.policies and args.reference is None:
        parser.error("provide --reference /path/to/Villafly/MultiDismantler")
    if args.edges and args.out is None:
        parser.error("choose --out for custom data")
    out = args.out or args.run / "evaluation"
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(32765)
    start = time.perf_counter()
    models = {}
    for cost in args.costs:
        if "compact" in args.policies:
            net, trained_cost, metrics = load_compact(args.run / cost / "best.pt")
            if cost != trained_cost:
                raise ValueError("checkpoint cost mismatch")
            models[cost, "compact"] = net
            print(f"Loaded {cost} step {metrics['update']}, {sum(p.numel() for p in net.parameters())} parameters")
        if "reference" in args.policies:
            models[cost, "reference"] = load_reference(args.reference, cost)
    with (out / "summary.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["cost", "dataset", "nodes", "graphs", "policy", "audc", "cstar",
                         "paper_edge_audc", "paper_edge_cstar", "mean_actions", "seconds"])
        for name, n, b, pairs in benchmark(args):
            for cost in args.costs:
                for policy in args.policies:
                    model = models.get((cost, policy))
                    tag = f"{name}_{n}_{cost}_{policy}"
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    scores, trace = evaluate_sparse(model, pairs, n, cost, "md" if model else policy,
                                                    b=b, capture=not args.eager)
                    torch.cuda.synchronize()
                    duration = time.perf_counter() - t
                    validate_trace(trace, n)
                    edge = edge_costs(pairs, n, trace["actions"])
                    edge_scores = measures(trace["ranks"], edge)
                    steps = (trace["actions"] >= 0).sum(0)
                    averages = torch.cat((scores.mean(0), edge_scores.mean(0),
                                          steps.float().mean().view(1))).tolist()
                    writer.writerow([cost, name, n, b, policy, *averages, round(duration, 5)])
                    log.flush()
                    trace.update(scores=scores, edge_costs=edge, edge_scores=edge_scores)
                    np.savez_compressed(out / (tag + ".npz"),
                                        **{k: v.cpu().numpy() for k, v in trace.items()})
                    print(f"{tag:36s} AUDC {averages[0]:.6f}   C* {averages[1]:.6f}   "
                          f"steps {averages[-1]:.1f}   {duration:.2f}s", flush=True)
    print(f"Total {time.perf_counter()-start:.2f}s")


if __name__ == "__main__":
    main()
