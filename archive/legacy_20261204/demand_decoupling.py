"""Paired task-demand reweighting on the existing overlap experiment."""
from concurrent.futures import ProcessPoolExecutor
import random

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from overlap import layers, summary
from pilot import EDGES, N, NETWORKS, ORDERS, OUT, SEED, connected_layer, lmcc

DEST = OUT / "demand_decoupling"
OVERLAPS = (0., .2, .4)
PROFILES = ("uniform", "near", "far")
METRICS = ["C", "F", "S", "H", "endpoint_failed", "outside_lmcc", "detour"]
CONTRASTS = (("near", "uniform"), ("far", "uniform"), ("near", "far"))


def simulate(sample):
    a, _ = connected_layer(np.random.default_rng([SEED, sample, 0]), True)
    initial = shortest_path(a, directed=False, unweighted=True)
    u, v = np.triu_indices(N, 1)
    d0 = initial[u, v]
    weights = np.stack([np.ones_like(d0), 1/d0, d0])
    weights *= EDGES / weights.sum(axis=1)[:, None]
    np.testing.assert_allclose(weights.sum(axis=1), EDGES)
    orders = [np.random.default_rng([SEED, sample, 2+r]).permutation(N) for r in range(ORDERS)]
    switches = random.Random(int(np.random.SeedSequence([SEED, sample, 100]).generate_state(1)[0]))
    rows = []
    for overlap, b, _ in layers(a, switches):
        if overlap not in OVERLAPS:
            continue
        for rep, order in enumerate(orders):
            for failed in range(0, 41, 2):
                active = order[failed:]
                nodes = lmcc(a, b, active)
                lookup = np.full(N, -1)
                lookup[nodes] = np.arange(len(nodes))
                valid = (lookup[u] >= 0) & (lookup[v] >= 0)
                alive = np.zeros(N, dtype=bool)
                alive[active] = True
                both_alive = alive[u] & alive[v]
                direct = weights @ (~both_alive) / EDGES
                outside = weights @ (both_alive & ~valid) / EDGES
                s = weights @ valid / EDGES
                f = np.zeros(len(PROFILES))
                detour = np.zeros(len(PROFILES))
                if np.any(valid):
                    dq = shortest_path(a[np.ix_(nodes, nodes)], directed=False, unweighted=True)
                    h_pair = d0[valid] / dq[lookup[u[valid]], lookup[v[valid]]]
                    assert np.all((h_pair > 0) & (h_pair <= 1))
                    w = weights[:, valid]
                    f = w @ h_pair / EDGES
                    detour = w @ (1-h_pair) / EDGES
                h = np.divide(f, s, out=np.zeros_like(s), where=s>0)
                for j, profile in enumerate(PROFILES):
                    rows.append((sample, overlap, rep, failed/N, profile, len(nodes)/N,
                                 f[j], s[j], h[j], direct[j], outside[j], detour[j]))
    return rows


def paired(frame, keys):
    groups = frame.set_index(["profile", "sample", *keys])
    diffs = []
    for treatment, reference in CONTRASTS:
        diff = groups.xs(treatment) - groups.xs(reference)
        diffs.append(diff.assign(contrast=f"{treatment}-{reference}"))
    return summary(pd.concat(diffs).reset_index().drop(columns="sample"), [*keys, "contrast"])


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [row for batch in pool.map(simulate, range(NETWORKS)) for row in batch]
    raw = pd.DataFrame(rows, columns=["sample", "overlap", "rep", "q", "profile", *METRICS])
    np.testing.assert_allclose(raw.F + raw.endpoint_failed + raw.outside_lmcc + raw.detour, 1)
    np.testing.assert_allclose(raw.F, raw.S*raw.H)
    np.testing.assert_allclose(raw.loc[raw.q == 0, ["C", "F", "S", "H"]], 1)
    key = ["sample", "overlap", "rep", "q"]
    previous = pd.read_csv(OUT / "overlap" / "trajectories.csv.gz")[key+["C"]]
    previous = previous[previous.overlap.isin(OVERLAPS)]
    joined = raw.merge(previous, on=key, how="left", validate="many_to_one", suffixes=("", "_original"))
    np.testing.assert_array_equal(joined.C, joined.C_original)
    np.testing.assert_array_equal(raw.groupby(key).size(), 3)
    uniform = raw[raw.profile == "uniform"]
    m = (uniform.C * N).round()
    np.testing.assert_allclose(uniform.S, m*(m-1)/(N*(N-1)))
    live = N - (uniform.q*N).round()
    np.testing.assert_allclose(uniform.endpoint_failed, 1-live*(live-1)/(N*(N-1)))
    raw.to_csv(DEST / "trajectories.csv.gz", index=False)
    curves = raw.groupby(["sample", "overlap", "profile", "q"])[METRICS].mean().reset_index()
    summary(curves.drop(columns="sample"), ["overlap", "profile", "q"]).to_csv(DEST / "curves.csv")
    points = curves[curves.q.isin([.1, .2, .3])]
    paired(points, ["overlap", "q"]).to_csv(DEST / "paired_points.csv")
    areas = []
    for keys, frame in curves.groupby(["sample", "overlap", "profile"]):
        area = np.trapz(frame[METRICS], x=frame.q, axis=0) / frame.q.max()
        areas.append([*keys, *area])
    areas = pd.DataFrame(areas, columns=["sample", "overlap", "profile", *METRICS])
    areas.to_csv(DEST / "network_areas.csv", index=False)
    paired(areas, ["overlap"]).to_csv(DEST / "paired_areas.csv")


if __name__ == "__main__":
    main()
