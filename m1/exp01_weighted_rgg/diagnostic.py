"""Describe LMCC plateaus and the initial fraction of active devices in the LMCC."""
from itertools import product
from pathlib import Path

import numpy as np

from benchmark import COSTS, DEGREES, FAMILIES, SIZES, POLICIES


def diagnostics(run):
    rows = []
    for kind,cost,k,p in product(FAMILIES,COSTS,DEGREES,POLICIES):
        initial, live, flat, steps, nontrivial = [], [], [], [], []
        for n in SIZES:
            with np.load(run/'communication'/f'{kind}_{n}_{k}_{cost}_{p}.npz') as z:
                r = z['ranks']
                a = z['actions'] >= 0
                initial.extend(r[0])
                live.extend(z['live'][0])
                flat.extend(((r[:-1]==r[1:]) & a).sum(0))
                steps.extend(a.sum(0))
                nontrivial.extend(r[0] > 1)
        with_steps = np.array(steps)>0
        assert np.array_equal(with_steps,nontrivial)
        plateau = np.array(flat)[with_steps] / np.array(steps)[with_steps]
        share = np.array(initial) / np.maximum(1,live)
        rows.append(dict(family=kind,cost=cost,k=k,policy=p,graphs=len(steps),
                         initially_terminal=int((~with_steps).sum()),
                         initial_lmcc_over_live=share.mean(),mean_actions=np.mean(steps),
                         mean_flat_steps=np.mean(flat),mean_flat_fraction=plateau.mean()))
    return rows
