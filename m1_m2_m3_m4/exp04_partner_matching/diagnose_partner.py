"""Exact mismatch decomposition and expected random rematching on validation graphs."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from partner_policy import ROOT
from verify_paths import stable
from analyze_paths import write


def harmonic(x, y):
    return np.divide(2*x*y, x+y, out=np.zeros_like(x+y, dtype=float), where=(x+y)>0)


def decompose(x, y):
    joint = (x > 0) & (y > 0)
    a, b = (v*joint for v in (x,y))
    X, Y = a.sum(-1), b.sum(-1)
    U = harmonic(x.sum(-1), y.sum(-1))
    T = harmonic(X, Y)
    B = harmonic(x,y).sum(-1)
    share = np.divide(a, a+b, out=np.zeros_like(a, dtype=float), where=joint)
    center = np.divide(X, X+Y, out=np.zeros_like(X, dtype=float), where=X+Y>0)
    variance = 2*((a+b)*(share-center[...,None])**2).sum(-1)
    np.testing.assert_allclose(T-B, variance, atol=1e-11)
    assert np.all(U >= T-1e-11) and np.all(T >= B-1e-11)
    return U, T, B, variance


def ring():
    a = np.zeros((2,12,12))
    for i in range(12):
        a[0,i,(i+1)%12] = a[0,(i+1)%12,i] = 2/3
    for i,j in [(0,3),(6,9),(1,4),(7,10),(2,8),(5,11)]:
        a[1,i,j] = a[1,j,i] = 1.
    return a


def pinv(w):
    _, label = connected_components(w, directed=False)
    p = np.linalg.pinv(np.diag(w.sum(1))-w, hermitian=True)
    r = p.diagonal()[:,None] + p.diagonal()[None,:] - 2*p
    mask = (label[:,None] == label[None,:]) & ~np.eye(len(w), dtype=bool)
    return np.divide(1., r, out=np.zeros_like(w), where=mask)


def examples():
    a = ring()
    x, y = map(pinv, a)
    U, T, B, variance = decompose(x, y)
    j = y.argmax(1)
    distance = abs(np.arange(12)-j)
    distance = np.minimum(distance, 12-distance)
    np.testing.assert_allclose(B, np.where(distance==3, 16/35, 4/11))
    np.testing.assert_allclose(T, B)
    rows = [dict(case='ring',i=i,j=j[i],distance=distance[i],U=U[i],T=T[i],B=B[i],
                 reach_loss=U[i]-T[i],strength_loss=variance[i]) for i in range(12)]
    # Two unweighted three-vertex paths. Relabeling endpoints in just one
    # layer exchanges the two strengths of vertex 0 without changing support.
    path = np.array([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]])
    x = pinv(path)
    for label, perm, gap in [('aligned',[0,1,2],0.), ('swapped',[0,2,1],1/6)]:
        y = x[np.ix_(perm,perm)]
        U,T,B,v = decompose(x,y)
        np.testing.assert_allclose([U[0],T[0],v[0]],[1.5,1.5,gap],atol=1e-12)
        rows.append(dict(case=label,i=0,j='',distance='',U=U[0],T=T[0],B=B[0],
                         reach_loss=U[0]-T[0],strength_loss=v[0]))
    return rows


def expected(x, y, mask):
    # Sum over all pairs of possible partners, then divide by the row count.
    m = mask.sum(-1)
    u, v = x*mask, y*mask
    return harmonic(u[:,:,None],v[:,None,:]).sum((1,2)) / np.maximum(1,m)


def diagnose(root):
    write(root/'examples.csv', examples())
    data = torch.load(ROOT/'m1_m4/exp01_factorial/data/val_uv.pt',map_location='cpu',weights_only=True)
    rng = np.random.default_rng(38091)
    rows = []
    for graph,(adj,alive,control) in enumerate(zip(*(t.numpy() for t in data))):
        live,_,c = stable(adj,alive.copy(),control)
        scale = c.sum((1,2))/(c>0).sum((1,2))
        for stage in ['initial','failure25']:
            if stage != 'initial':
                live[rng.choice(np.flatnonzero(live),size=live.sum()//4,replace=False)] = False
                live,_,c = stable(adj,live,control)
            x,y = c/scale[:,None,None]
            U,T,B,v = decompose(x,y)
            peers = live[:,None] & live[None,:] & ~np.eye(len(x),dtype=bool)
            common = (x>0) & (y>0)
            shuffled = expected(x,y,peers)
            within = expected(x,y,common)
            for i in np.flatnonzero(live):
                rows.append(dict(graph=graph,stage=stage,i=i,peers=peers[i].sum(),
                                 common=common[i].sum(),U=U[i],T=T[i],B=B[i],
                                 reach_loss=U[i]-T[i],strength_loss=v[i],
                                 random_all=shuffled[i],random_common=within[i]))
    write(root/'nodes.csv', rows)
    out = []
    for stage in ['initial','failure25']:
        z = [r for r in rows if r['stage']==stage]
        def col(name):
            return np.array([r[name] for r in z])
        U,T,B = map(col,['U','T','B'])
        ok = B>0
        def rel(name):
            return 100*abs(col(name)[ok]/B[ok]-1)
        out.append(dict(stage=stage,nodes=len(z),positive=ok.sum(),graphs=len({r['graph'] for r in z}),
            reach_pct=100*(U-T).sum()/U.sum(),strength_pct=100*(T-B).sum()/U.sum(),
            all_median_pct=np.median(rel('random_all')),common_median_pct=np.median(rel('random_common')),
            all_p90_pct=np.percentile(rel('random_all'),90),common_p90_pct=np.percentile(rel('random_common'),90),
            fully_sampled_pct=100*(col('common')[ok]<=8).mean()))
    write(root/'diagnostics.csv', out)
    for r in out:
        print(r)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    diagnose(p.parse_args().root)
