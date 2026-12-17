"""Random-failure pilot for aligned undirected duplex networks. Run with python pilot.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist
from scipy.stats import t

OUT = Path(__file__).resolve().parent / "results"
N, EDGES, NETWORKS, ORDERS, SEED = 100, 250, 30, 10, 20261204
METRICS = ["C", "F", "S", "H", "L_S", "L_H"]


def connected_layer(rng, geometric):
    u, v = np.triu_indices(N, 1)
    tries = 0
    while True:
        tries += 1
        if geometric:
            # Choose the sample-specific radius giving exactly EDGES undirected edges.
            distances = pdist(rng.random((N, 2)))
            chosen = np.argpartition(distances, EDGES - 1)[:EDGES]
        else:
            chosen = rng.choice(len(u), EDGES, replace=False)
        graph = np.zeros((N, N), dtype=bool)
        graph[u[chosen], v[chosen]] = True
        graph |= graph.T.copy()
        if connected_components(graph, directed=False, return_labels=False) == 1:
            return graph, tries


def lmcc(a, b, active):
    """Refine all candidate blocks in both induced layers until jointly connected."""
    todo = [np.sort(active)]
    best = np.array([], dtype=int)
    while todo:
        nodes = todo.pop()
        if not len(nodes) or len(nodes) < len(best):
            continue
        for graph in (a, b):
            count, labels = connected_components(graph[np.ix_(nodes, nodes)], directed=False)
            if count > 1:
                todo.extend(nodes[labels == j] for j in range(count))
                break
        else:
            if len(nodes) > len(best) or nodes[0] < best[0]:
                best = nodes
    return best


def evaluate(a, b, original_dist, demands, active):
    nodes = lmcc(a, b, active)
    block = np.ix_(nodes, nodes)
    u, v = np.where(np.triu(b[block], 1))
    valid = len(u)
    s = valid / demands
    h = f = 0.0
    if valid:
        dist = shortest_path(a[block], directed=False, unweighted=True)
        ratios = original_dist[nodes[u], nodes[v]] / dist[u, v]
        assert np.all((ratios > 0) & (ratios <= 1))
        h = ratios.mean()
        f = ratios.sum() / demands
    return dict(C=len(nodes) / len(a), F=f, S=s, H=h, L_S=1-s, L_H=s*(1-h),
                lmcc_size=len(nodes), outside_service=len(active)-len(nodes), valid=valid)


def run():
    OUT.mkdir(exist_ok=True)
    rows, samples = [], []
    for sample in range(NETWORKS):
        def stream(part):
            return np.random.default_rng([SEED, sample, part])

        a, tries_a = connected_layer(stream(0), True)
        b, tries_b = connected_layer(stream(1), False)
        samples.append(dict(sample=sample, tries_A=tries_a, tries_B=tries_b,
                            overlap=np.triu(a & b, 1).sum()/EDGES))
        initial = shortest_path(a, directed=False, unweighted=True)
        for rep in range(ORDERS):
            order = stream(2+rep).permutation(N)
            for failed in range(41):
                result = evaluate(a, b, initial, EDGES, order[failed:])
                rows.append(dict(sample=sample, rep=rep, failed=failed, q=failed/N, **result))
    raw = pd.DataFrame(rows)
    np.testing.assert_allclose(raw.F, raw.S * raw.H)
    np.testing.assert_allclose(raw.F + raw.L_S + raw.L_H, 1)
    np.testing.assert_allclose(raw.loc[raw.failed == 0, ["C", "F", "S", "H"]], 1)
    raw.to_csv(OUT / "trajectories.csv.gz", index=False)
    pd.DataFrame(samples).to_csv(OUT / "sampling.csv", index=False)

    # Each independently generated duplex has equal weight.
    per_graph = raw.groupby(["sample", "q"])[METRICS].mean().reset_index()
    grouped = per_graph.groupby("q")[METRICS]
    mean = grouped.mean()
    half = t.ppf(0.975, NETWORKS-1) * grouped.sem()
    summary = pd.concat([mean, (mean-half).add_suffix("_lo"), (mean+half).add_suffix("_hi")], axis=1)
    summary.to_csv(OUT / "curves.csv")
    areas = []
    for sample, group in per_graph.groupby("sample"):
        rc, rf = np.trapz(group[["C", "F"]], x=group.q, axis=0) / group.q.max()
        areas.append(dict(sample=sample, R_C=rc, R_F=rf, D=rc-rf))
    pd.DataFrame(areas).to_csv(OUT / "areas.csv", index=False)
    return summary


if __name__ == "__main__":
    run()
