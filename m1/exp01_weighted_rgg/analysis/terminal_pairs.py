"""Check for nonzero functional conductance at the archived LMCC stopping time."""
import csv
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def terminal_pairs(edges, n, actions, live):
    active = np.ones(n, dtype=bool)
    active[actions[actions >= 0]] = False
    layers = []
    for layer in range(2):
        u, v = edges[1:, edges[0] == layer]
        adj = csr_matrix((np.ones(len(u), np.int32), (u, v)), shape=(n, n))
        layers.append(adj + adj.T)
    # Peeling is monotone. Removing the whole action prefix then stabilizing yields
    # the same survivors as stabilizing after each action.
    while True:
        keep = active & (layers[0].dot(active) > 0) & (layers[1].dot(active) > 0)
        if np.array_equal(keep, active):
            break
        active = keep
    assert active.sum() == live
    labels = [connected_components(m[active][:, active], directed=False)[1] for m in layers]
    _, counts = np.unique(np.stack(labels, axis=1), axis=0, return_counts=True)
    return int((counts*(counts-1)//2).sum())


def main():
    run = Path(__file__).resolve().parents[1]/'runs/main'
    rows = []
    for path in sorted((run/'graphs').glob('*.npz')):
        kind, n, k = path.stem.split('_')
        with np.load(path) as z:
            idx = z['indices']
        for cost in ['unit', 'degree']:
            with np.load(run/'communication'/f'{path.stem}_{cost}_m1.npz') as z:
                actions, live, rank = z['actions'], z['live'][-1], z['ranks'][-1]
            for i, remaining in enumerate(live):
                assert rank[i] <= 1
                pairs = terminal_pairs(idx[1:, idx[0] == i], int(n), actions[:,i], remaining)
                rows.append([kind, n, k, i, cost, rank[i], remaining, pairs, int(pairs > 0)])
    with Path(__file__).with_suffix('.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['family','N','target_k','graph_index','cost','lmcc','live','reachable_pairs_both_layers','positive_F'])
        w.writerows(rows)
    print(sum(r[-1] for r in rows), '/', len(rows))
    print('k=6:', sum(r[-1] for r in rows if r[2]=='6'), '/', sum(r[2]=='6' for r in rows))


if __name__ == '__main__':
    main()
