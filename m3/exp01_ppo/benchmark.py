"""Paired tests with the original sparse evaluator. Save one row per graph."""
import argparse
import csv
import json
from pathlib import Path
import torch
from ppo import BASE
from md.checkpoints import load_compact
from md.datasets import FAMILIES, SIZES, REAL, synthetic, real
from md.sparse import as_pairs, evaluate_sparse
from evaluate import validate_trace


def benchmarks():
    for n in SIZES:
        graphs = [synthetic(f, n)[0] for f in FAMILIES]
        ids = [(f, i) for f, group in zip(FAMILIES, graphs) for i in range(len(group))]
        yield "synthetic", n, ids, as_pairs(torch.cat(graphs))
    for name, (_, n, _) in REAL.items():
        if n < 1000:
            yield "real", n, [(name, 0)], real(name)[0]


def compare(root):
    models = {}
    for seed in (2026, 2027, 2028):
        for cost in ("unit", "degree"):
            for algo in ("dqn", "ppo"):
                folder = root / algo / str(seed) / cost
                history = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines()]
                assert [r["update"] for r in history] == [250, 500, 1000, 1500, 2000, 2500]
                for label, file in [("best", "best"), ("last", "last"),
                                    ("equal_episodes", "episodes11000" if algo == "ppo" else "last")]:
                    model, actual_cost, rec = load_compact(folder / (file + ".pt"))
                    assert cost == actual_cost
                    if label == "best":
                        assert rec == min(history, key=lambda r: r["val_audc"])
                    if label == "equal_episodes":
                        assert rec["episodes"] == 11000
                    if label == "last":
                        assert rec["update"] == 2500
                    key = (algo, seed, cost, rec["update"])
                    if key not in models:
                        models[key] = (model, rec, [])
                    models[key][2].append(label)
    with (root / "scores.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["suite", "dataset", "nodes", "graph", "cost", "algorithm", "seed",
                         "checkpoint", "update", "episodes", "transitions", "seconds", "audc", "cstar"])
        for suite, n, ids, pairs in benchmarks():
            for (algo, seed, cost, u), (model, rec, labels) in models.items():
                scores, trace = evaluate_sparse(model, pairs, n, cost, b=len(ids))
                validate_trace(trace, n)
                for (dataset, i), (audc, cstar) in zip(ids, scores.tolist()):
                    for label in labels:
                        writer.writerow([suite, dataset, n, i, cost, algo, seed, label, u,
                                         rec["episodes"], rec["transitions"], rec["seconds"], audc, cstar])
            file.flush()
            print(suite, n, len(ids), "graphs tested,", len(models), "distinct model checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    compare(parser.parse_args().root)
