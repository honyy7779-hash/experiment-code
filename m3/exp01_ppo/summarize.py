"""Summarize paired held-out scores and separate training-seed and graph variability."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

SEEDS = (2026, 2027, 2028)
COSTS = ("unit", "degree")
ALGOS = ("dqn", "ppo")
LABELS = ("best", "last", "equal_episodes")


def save(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(root):
    values = {}
    budgets = {}
    with (root / "scores.csv").open() as file:
        for r in csv.DictReader(file):
            group = r["checkpoint"], r["cost"], r["algorithm"], int(r["seed"])
            graph = r["suite"], int(r["nodes"]), r["dataset"], int(r["graph"])
            v = values.setdefault(group, {})
            assert graph not in v
            v[graph] = float(r["audc"]), float(r["cstar"])
            budget = {k: float(r[k]) for k in ["update", "episodes", "transitions", "seconds"]}
            assert budgets.setdefault(group, budget) == budget
    graphs = sorted(next(iter(values.values())))
    assert all(sorted(v) == graphs for v in values.values())
    synthetic = np.array([g[0] == "synthetic" for g in graphs])
    assert synthetic.sum() == 360 and len(graphs) == 363
    # Identical resampled graph IDs for every seed and both algorithms.
    rng = np.random.default_rng(312)
    draws = rng.integers(0, 20, (4000, 18, 20)) + np.arange(18)[None, :, None] * 20
    masks = {"synthetic": synthetic}
    for n in sorted({g[1] for g in graphs if g[0] == "synthetic"}):
        masks[str(n)] = np.array([g[1] == n for g in graphs]) & synthetic
    for suite, n, name, i in graphs:
        if suite == "real":
            masks[name] = np.array([g[2] == name for g in graphs])
    summary, seeds, resources = [], [], []
    for label in LABELS:
        for cost in COSTS:
            scores = np.array([[[values[label, cost, a, s][g] for g in graphs]
                                for s in SEEDS] for a in ALGOS])
            assert np.isfinite(scores).all()
            for j, a in enumerate(ALGOS):
                for i, s in enumerate(SEEDS):
                    row = dict(checkpoint=label, cost=cost, algorithm=a, seed=s)
                    resources.append(dict(**row, **budgets[label, cost, a, s]))
            for name, mask in masks.items():
                subset = scores[:, :, mask]
                per_seed = subset.mean(2)
                for i, seed in enumerate(SEEDS):
                    d, p = per_seed[:, i]
                    seeds.append(dict(checkpoint=label, cost=cost, dataset=name, seed=seed,
                                      dqn_audc=d[0], ppo_audc=p[0], audc_pct=100*(p[0]/d[0]-1),
                                      dqn_cstar=d[1], ppo_cstar=p[1], cstar_pct=100*(p[1]/d[1]-1)))
                if name == "synthetic":
                    paired = subset.mean(1)
                    resampled = paired[:, draws].mean((2, 3))
                    ci = np.percentile(100*(resampled[1]/resampled[0]-1), [2.5, 97.5], axis=0)
                for j, metric in enumerate(("audc", "cstar")):
                    d, p = per_seed[:, :, j].mean(1)
                    lo, hi = ci[:, j] if name == "synthetic" else ("", "")
                    summary.append(dict(checkpoint=label, cost=cost, dataset=name, graphs=int(mask.sum()),
                                        metric=metric, dqn=d, ppo=p, change_pct=100*(p/d-1),
                                        seeds_ppo_lower=int((per_seed[1,:,j]<per_seed[0,:,j]).sum()),
                                        graph_ci_low_pct=lo, graph_ci_high_pct=hi))
    save(root / "summary.csv", summary)
    save(root / "per_seed.csv", seeds)
    save(root / "budgets.csv", resources)
    for r in summary:
        if r["dataset"] == "synthetic":
            print("{checkpoint:15} {cost:6} {metric:5} {dqn:.6f} {ppo:.6f} {change_pct:+.2f}% "
                  "[{graph_ci_low_pct:+.2f}, {graph_ci_high_pct:+.2f}] {seeds_ppo_lower}/3".format(**r))


def curves(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for cost, ax in zip(COSTS, axes):
        for algo, color in zip(ALGOS, ("#385784", "#bf541c")):
            paths = [root / algo / str(s) / cost / "train.jsonl" for s in SEEDS]
            logs = [[json.loads(line) for line in f.read_text().splitlines()] for f in paths]
            y = np.array([[r["val_audc"] for r in log] for log in logs])
            x = [r["update"] for r in logs[0]]
            ax.plot(x, y.mean(0), "o-", label=algo.upper(), color=color, markersize=4)
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.13)
        ax.set(title=cost.capitalize() + " cost", xlabel="Optimizer updates", xticks=x)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Validation AUDC (lower is better)")
    fig.suptitle("Three training seeds  /  mean and range", fontsize=12)
    fig.savefig(root / "validation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    args = parser.parse_args()
    summarize(args.root)
    curves(args.root)
