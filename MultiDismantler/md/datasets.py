"""Load benchmark data and custom two-layer edge lists."""
from pathlib import Path
import numpy as np
import torch

REVISION = "f554947e9762cdc18668e31bf8f8beb4e3fde3bf"
REAL = {
    "FAO": ("fao_trade_multiplex", 214, (3, 24)),
    "Celegans": ("celegans_connectome_multiplex", 279, (2, 3)),
    "Drosophila": ("drosophila_melanogaster_multiplex", 676, (5, 6)),
    "FbTw": ("fb-tw", 1043, (1, 2)),
    "NetSci": ("netsci_co-authorship_multiplex", 1400, (1, 2)),
    "Sacchpomb": ("sacchpomb_genetic_multiplex", 4092, (4, 6)),
    "Homo": ("homo_genetic_multiplex", 18222, (1, 2)),
    "Sanremo2016": ("Sanremo2016_final_multiplex", 56562, (1, 2)),
}
SIZES = [32, 64, 128, 256, 512, 1024]
FAMILIES = ["g", "gamma", "k"]
DATA = Path(__file__).resolve().parent.parent / "data"


def read_edges(path, n, layers=(1, 2), base=1):
    """Text columns layer, src, dst [, ...]. Ignore weights, self-loops and duplicates."""
    if n < 1 or len(layers) != 2 or layers[0] == layers[1]:
        raise ValueError("expected a positive vertex count and two distinct layer IDs")
    rows = np.loadtxt(path, dtype=np.int64, usecols=(0, 1, 2), ndmin=2)
    layer, u, v = torch.as_tensor(rows, device="cuda").T
    pick = ((layer == layers[0]) | (layer == layers[1])) & (u != v)
    x = torch.minimum(u, v)[pick] - base
    y = torch.maximum(u, v)[pick] - base
    if ((x < 0) | (y >= n)).any().item():
        raise ValueError("node ID out of range, check --nodes and --base")
    code = ((layer[pick] == layers[1]).long()*n + x)*n + y
    code = torch.unique(code)
    return torch.stack((code//(n*n), (code//n) % n, code % n))


def to_dense(pairs, n):
    a = torch.zeros((1, 2, n, n), device=pairs.device, dtype=torch.bool)
    layer, u, v = pairs
    a[0, layer, u, v] = True
    a[0, layer, v, u] = True
    return a, torch.ones((1, n), device=a.device, dtype=torch.bool)


def synthetic(family, n):
    with np.load(DATA / "synthetic.npz", allow_pickle=False) as archive:
        a = torch.as_tensor(archive[f"{family}_{n}"], device="cuda")
    return a, torch.ones((len(a), n), device="cuda", dtype=torch.bool)


def real(name):
    with np.load(DATA / "real.npz", allow_pickle=False) as archive:
        return torch.as_tensor(archive[name], device="cuda", dtype=torch.long), REAL[name][1]
