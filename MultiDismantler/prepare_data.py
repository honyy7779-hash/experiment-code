"""Repackage the published benchmark from a local Villafly/MultiDismantler checkout."""
import argparse
import shutil
import numpy as np
import torch

from md.datasets import DATA, REAL, SIZES, FAMILIES, read_edges
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    source = parser.parse_args().repo / "data"
    DATA.mkdir(exist_ok=True)
    shutil.copyfile(source / "LICENSE", DATA / "LICENSE")
    synthetic = {}
    for family in FAMILIES:
        for n in SIZES:
            folder = source / "synthetic" / f"data_{family}" / f"syn_{n}"
            graphs = []
            for i in range(20):
                a = torch.stack([torch.as_tensor(np.load(folder / f"adj{l}_{i}.npy",
                                                        allow_pickle=False), device="cuda")
                                 for l in (1, 2)])
                graphs.append(a.bool())
            a = torch.stack(graphs)
            assert a.shape == (20, 2, n, n)
            assert not a.diagonal(dim1=-1, dim2=-2).any() and torch.equal(a, a.transpose(-2, -1))
            synthetic[f"{family}_{n}"] = a.cpu().numpy()
    np.savez_compressed(DATA / "synthetic.npz", **synthetic)
    real = {}
    for name, (file, n, layers) in REAL.items():
        pairs = read_edges(source / "real" / (file + ".edges"), n, layers)
        print(name, n, pairs.size(1))
        real[name] = pairs.int().cpu().numpy()
    np.savez_compressed(DATA / "real.npz", **real)


if __name__ == "__main__":
    main()
