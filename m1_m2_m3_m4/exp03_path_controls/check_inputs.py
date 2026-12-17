"""Measure what unitization removes, on the original 512 validation states only."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from control_policy import ControlEnv, read
from path_policy import PathEnv


@torch.no_grad()
def diagnose(root):
    graphs = read('val_uv')
    original = PathEnv(graphs, 'local')
    unit = ControlEnv(graphs, 'H')
    assert torch.equal(unit.edges, original.edges)
    assert torch.equal(unit.weights, original.weights)
    x, z = original.observation(), unit.observation()
    n = original.edges.size(-1)
    assert torch.equal(x[:,1], z[:,1])  # data layer always had unit weights
    a = unit.edges.double()
    two = (a @ a) * .5
    two.diagonal(dim1=-2,dim2=-1).zero_()
    peak = a.sum(-1).amax(-1)[:,:,None,None]
    scaled = two * (peak / two.sum(-1).amax(-1)[:,:,None,None].clamp_min(1.))
    torch.testing.assert_close(z[:,:,:n], a.float(), rtol=0, atol=0)
    torch.testing.assert_close(z[:,:,n:2*n], scaled.float(), rtol=0, atol=0)
    # Only comparisons within the same graph are meaningful after rescaling.
    r, s = x[:,0,-2].cpu().numpy(), z[:,0,-2].cpu().numpy()
    mask = original.alive.cpu().numpy()
    rows = []
    for i,live in enumerate(mask):
        u,v = r[i,live],s[i,live]
        corr = spearmanr(u,v).statistic if np.ptp(u)>0 and np.ptp(v)>0 else np.nan
        top_overlap = bool(np.any((u == u.max()) & (v == v.max())))
        rows.append([f'val_uv_{i}',int(live.sum()),float(corr),int(top_overlap)])
    with (root/'unit_inputs.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','live','q_spearman','shared_top_relay'])
        w.writerows(rows)
    rho = np.array([row[2] for row in rows])
    print('Unit T verified from common neighbors. Data-layer inputs identical.')
    print('Control-layer rank correlation of q: mean', np.nanmean(rho), 'valid', np.isfinite(rho).sum())
    print('Graphs with overlapping top relay sets:',sum(r[3] for r in rows),'/',len(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    diagnose(p.parse_args().root)
