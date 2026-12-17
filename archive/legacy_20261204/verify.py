"""Independent small-graph checks for the random-failure pilot."""
from itertools import combinations
import numpy as np
import networkx as nx
from scipy.sparse.csgraph import shortest_path
from pilot import lmcc, evaluate

rng = np.random.default_rng(519)
for _ in range(80):
    graphs = [nx.gnp_random_graph(8, rng.uniform(.15, .8), seed=int(rng.integers(10**8))) for _ in range(2)]
    a, b = [nx.to_numpy_array(g, dtype=bool) for g in graphs]
    active = np.flatnonzero(rng.random(8) < .85)
    expected = ()
    for size in range(len(active), 0, -1):
        expected = next((group for group in combinations(active, size)
                         if all(nx.is_connected(g.subgraph(group)) for g in graphs)), ())
        if expected:
            break
    assert tuple(lmcc(a, b, active)) == expected

# A cycle allows one demand to detour from two to three hops after removing node 1.
a = nx.to_numpy_array(nx.cycle_graph(5), dtype=bool)
b = nx.to_numpy_array(nx.complete_graph(5), dtype=bool)
dist = shortest_path(a, directed=False, unweighted=True)
active = np.array([0, 2, 3, 4])
r = evaluate(a, b, dist, 10, active)
np.testing.assert_allclose([r[k] for k in ("C", "S", "H", "F")], [.8, .6, 17/18, 17/30])
for size in range(6):
    for group in combinations(range(5), size):
        r = evaluate(a, a, dist, 5, np.array(group, dtype=int))
        assert r["H"] == int(r["valid"] > 0) and r["F"] == r["S"]
print("Passed subset enumeration, hand-computed detour, and full-overlap checks.")
