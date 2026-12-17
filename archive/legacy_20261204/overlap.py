"""Paired random-failure experiment with degree-preserving overlap levels."""
from concurrent.futures import ProcessPoolExecutor
import random

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.stats import t

from pilot import EDGES, METRICS, N, NETWORKS, ORDERS, OUT, SEED, connected_layer, evaluate

DEST = OUT / "overlap"
SHARED = (250, 200, 150, 100, 50, 0)
AREA_COLS = ["R_C", "R_F", "R_S", "R_H", "mean_L_S", "mean_L_H", "D_abs"]


def layers(a, rng):
    """Descend from B=A by random, connected, strictly overlap-reducing switches."""
    b = nx.from_numpy_array(a)
    edges = list(b.edges())
    shared = set(range(len(edges)))
    for target in SHARED:
        tries = 0
        while len(shared) > target:
            tries += 1
            if tries > 100000:
                raise RuntimeError(f"Cannot reach {target} shared edges")
            i = rng.choice(sorted(shared))
            j = rng.randrange(len(edges))
            u, v = edges[i]
            x, y = edges[j]
            if len({u, v, x, y}) < 4:
                continue
            if rng.randrange(2):
                x, y = y, x
            new = [(u, x), (v, y)]
            if any(b.has_edge(*e) for e in new):
                continue
            count = len(shared) - 1 - (j in shared) + sum(int(a[e]) for e in new)
            if not target <= count < len(shared):
                continue
            old = [edges[i], edges[j]]
            b.remove_edges_from(old)
            b.add_edges_from(new)
            if not nx.is_connected(b):
                b.remove_edges_from(new)
                b.add_edges_from(old)
                continue
            for index, edge in zip((i, j), new):
                edges[index] = edge
                if a[edge]:
                    shared.add(index)
                else:
                    shared.discard(index)
        matrix = nx.to_numpy_array(b, nodelist=range(N), dtype=bool)
        np.testing.assert_array_equal(a.sum(axis=1), matrix.sum(axis=1))
        assert np.triu(a & matrix, 1).sum() == target and nx.is_connected(b)
        yield target / EDGES, matrix, nx.average_clustering(b)


def replicate(sample):
    a, _ = connected_layer(np.random.default_rng([SEED, sample, 0]), True)
    initial = shortest_path(a, directed=False, unweighted=True)
    orders = [np.random.default_rng([SEED, sample, 2+r]).permutation(N) for r in range(ORDERS)]
    switches = random.Random(int(np.random.SeedSequence([SEED, sample, 100]).generate_state(1)[0]))
    topology, rows = [], []
    for omega, b, clustering in layers(a, switches):
        topology.append((sample, omega, clustering, initial[np.triu(b, 1)].mean()))
        for rep, order in enumerate(orders):
            for failed in range(0, 41, 2):
                value = evaluate(a, b, initial, EDGES, order[failed:])
                if omega == 1:
                    assert value["H"] == int(value["valid"] > 0) and value["F"] == value["S"]
                rows.append((sample, omega, rep, failed/N, *[value[k] for k in METRICS]))
    return rows, topology


def summary(frame, keys):
    grouped = frame.groupby(keys)
    mean = grouped.mean()
    half = grouped.sem().mul(t.ppf(.975, grouped.size()-1), axis=0)
    return mean.join((mean-half).add_suffix("_lo")).join((mean+half).add_suffix("_hi"))


def main():
    DEST.mkdir(exist_ok=True)
    records, controls = [], []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for rows, topology in pool.map(replicate, range(NETWORKS)):
            records.extend(rows)
            controls.extend(topology)
    raw = pd.DataFrame(records, columns=["sample", "overlap", "rep", "q", *METRICS])
    np.testing.assert_allclose(raw.F, raw.S * raw.H)
    np.testing.assert_allclose(raw.F + raw.L_S + raw.L_H, 1)
    np.testing.assert_allclose(raw.loc[raw.q == 0, ["C","S","F","H"]], 1)
    raw.to_csv(DEST / "trajectories.csv.gz", index=False)
    pd.DataFrame(controls, columns=["sample", "overlap", "B_clustering", "initial_demand_hops"]).to_csv(
        DEST / "topology.csv", index=False)
    raw["abs_gap"] = abs(raw.C-raw.F)
    curves = raw.groupby(["sample", "overlap", "q"])[METRICS + ["abs_gap"]].mean().reset_index()
    summary(curves.drop(columns="sample"), ["overlap", "q"]).to_csv(DEST / "curves.csv")
    areas = []
    for (sample, omega), group in curves.groupby(["sample", "overlap"]):
        area = np.trapz(group[METRICS + ["abs_gap"]], x=group.q, axis=0) / group.q.max()
        areas.append([sample, omega, *area])
    per_graph = pd.DataFrame(areas, columns=["sample", "overlap", *AREA_COLS])
    per_graph["D"] = per_graph.R_C - per_graph.R_F
    per_graph["mean_C_minus_S"] = per_graph.R_C - per_graph.R_S
    np.testing.assert_allclose(per_graph.D, per_graph.mean_C_minus_S + per_graph.mean_L_H)
    per_graph.to_csv(DEST / "areas.csv", index=False)
    summary(per_graph.drop(columns="sample"), "overlap").to_csv(DEST / "area_summary.csv")
    paired = per_graph.set_index(["sample", "overlap"])
    differences = paired.sub(paired.xs(0, level="overlap"), level="sample").reset_index()
    summary(differences.drop(columns="sample"), "overlap").to_csv(DEST / "change_from_zero.csv")


if __name__ == "__main__":
    main()
