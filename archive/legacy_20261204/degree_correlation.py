"""Random failures with fixed layer topologies and overlap, varying node alignment."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from overlap import AREA_COLS, summary
from pilot import EDGES, METRICS, N, NETWORKS, ORDERS, OUT, SEED, connected_layer, evaluate

DEST = OUT / "degree_correlation"
TARGETS = (-0.6, 0., 0.6)
TOLERANCE = 0.025
SHARED_EDGES = 12
ALIGNMENTS = 3


def draw_mapping(a, b, target, rng):
    """Rank-match B degrees to noisy physical degree scores, then check both constraints."""
    da = a.sum(axis=1)
    db = b.sum(axis=1)
    za = (da - da.mean()) / da.std()
    zb = (db - db.mean()) / db.std()
    u, v = np.where(np.triu(a, 1))
    for attempt in range(1, 100001):
        scores = target * za + np.sqrt(1-target**2) * rng.standard_normal(N)
        permutation = np.empty(N, dtype=int)
        permutation[np.argsort(scores)] = np.lexsort((rng.random(N), db))
        rho = np.mean(za * zb[permutation])
        if abs(rho-target) <= TOLERANCE and b[permutation[u], permutation[v]].sum() == SHARED_EDGES:
            return permutation, attempt
    raise RuntimeError(f"Unreached mapping constraints for target {target}")


def simulate(sample):
    def stream(*parts):
        return np.random.default_rng([SEED, sample, *parts])

    a, _ = connected_layer(stream(0), True)
    b, _ = connected_layer(stream(1), False)
    initial = shortest_path(a, directed=False, unweighted=True)
    orders = [stream(2+n).permutation(N) for n in range(ORDERS)]
    rows, mappings = [], []
    for group, target in enumerate(TARGETS):
        for alignment in range(ALIGNMENTS):
            p, tries = draw_mapping(a, b, target, stream(120, group, alignment))
            aligned = b[np.ix_(p, p)]
            np.testing.assert_array_equal(np.sort(p), np.arange(N))
            shared = np.triu(a & aligned, 1).sum()
            rho = np.corrcoef(a.sum(axis=1), aligned.sum(axis=1))[0, 1]
            assert shared == SHARED_EDGES and abs(rho-target) <= TOLERANCE
            mappings.append((sample, target, alignment, rho, shared, tries, initial[np.triu(aligned, 1)].mean(),
                             " ".join(map(str, p))))
            for rep, order in enumerate(orders):
                for failed in range(0, 41, 2):
                    value = evaluate(a, aligned, initial, EDGES, order[failed:])
                    rows.append((sample, target, alignment, rep, failed/N, *[value[k] for k in METRICS]))
    return rows, mappings


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows, mappings = [], []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for data, controls in pool.map(simulate, range(NETWORKS)):
            rows.extend(data)
            mappings.extend(controls)
    raw = pd.DataFrame(rows, columns=["sample", "target", "alignment", "rep", "q", *METRICS])
    np.testing.assert_allclose(raw.F, raw.S*raw.H)
    np.testing.assert_allclose(raw.F + raw.L_S + raw.L_H, 1)
    np.testing.assert_allclose(raw.loc[raw.q == 0, ["C","F","S","H"]], 1)
    raw.to_csv(DEST / "trajectories.csv.gz", index=False)
    pd.DataFrame(mappings, columns=["sample", "target", "alignment", "rho", "shared_edges", "attempts",
                                    "initial_demand_hops", "physical_to_original_B"]).to_csv(
        DEST / "mappings.csv", index=False)
    raw["abs_gap"] = abs(raw.C-raw.F)
    metrics = METRICS + ["abs_gap"]
    curves = raw.groupby(["sample", "target", "q"])[metrics].mean().reset_index()
    summary(curves.drop(columns="sample"), ["target", "q"]).to_csv(DEST / "curves.csv")
    areas = []
    for (sample, target), group in curves.groupby(["sample", "target"]):
        area = np.trapz(group[metrics], x=group.q, axis=0) / group.q.max()
        areas.append([sample, target, *area])
    areas = pd.DataFrame(areas, columns=["sample", "target", *AREA_COLS])
    areas["D"] = areas.R_C - areas.R_F
    areas["mean_C_minus_S"] = areas.R_C - areas.R_S
    np.testing.assert_allclose(areas.D, areas.mean_C_minus_S + areas.mean_L_H)
    areas.to_csv(DEST / "areas.csv", index=False)
    summary(areas.drop(columns="sample"), "target").to_csv(DEST / "area_summary.csv")
    groups = areas.set_index(["target", "sample"])
    contrasts = []
    for low, high in [(-.6, 0.), (0., .6), (-.6, .6)]:
        diff = groups.xs(high) - groups.xs(low)
        contrasts.append(diff.assign(low=low, high=high))
    summary(pd.concat(contrasts), ["low", "high"]).to_csv(DEST / "paired.csv")


if __name__ == "__main__":
    main()
