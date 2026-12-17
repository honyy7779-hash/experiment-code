"""Paired statistics for fixed-policy prediction gain and actor performance."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp
from probe import SEEDS, COSTS, GROUPS


def write(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fixed(root):
    rows, by_seed = [], []
    for cost in COSTS:
        mses, active = [], []
        for seed in SEEDS:
            with np.load(root / "probe" / f"{cost}_{seed}.npz") as data:
                assert list(data["groups"]) == GROUPS
                count = data["steps"]
                np.testing.assert_equal(np.bincount(data["ids"], minlength=len(count)), count)
                assert np.array_equal(data["epochs"], data["validation"].argmin(0) + 1)
                err = (data["estimates"].astype(float) - data["y"])**2
                mse = np.array([np.bincount(data["ids"], e, minlength=len(count)) / np.maximum(count, 1)
                                for e in err])
                np.testing.assert_allclose(mse, data["mse"], atol=1.e-8, rtol=1.e-5)
                mses.append(mse)
                active.append(count > 0)
                for j, name in enumerate(GROUPS):
                    by_seed.append(dict(cost=cost, seed=seed, group=name, epoch=data["epochs"][j],
                                        graphs=sum(count>0), transitions=sum(count), mse=mse[j,count>0].mean()))
        assert np.array_equal(active, np.broadcast_to(active[0], np.shape(active)))
        mse = np.stack(mses)[:, :, active[0]]
        # Average over the three actors on a given graph before testing.
        for j in range(1, len(GROUPS)):
            b = 0 if j == 1 else 1
            gains = mse[:, b] - mse[:, j]
            diff = gains.mean(0)
            a, z = mse[:, b].mean(), mse[:, j].mean()
            p = ttest_1samp(diff, 0., alternative="greater").pvalue
            rows.append(dict(cost=cost, base=GROUPS[b], feature=GROUPS[j], n=len(diff),
                             mse_base=a, mse_new=z, gain=a-z, reduction_pct=100*(1-z/a),
                             wins=int((gains.mean(1)>0).sum()), p=p))
    # Holm family contains 2 baseline and 8 incremental tests.
    previous = 0.
    for i, r in enumerate(sorted(rows, key=lambda x: x["p"])):
        previous = min(1., max(previous, r["p"]*(len(rows)-i)))
        r["holm_p"] = previous
    write(root / "prediction.csv", rows)
    write(root / "prediction_seeds.csv", by_seed)


def actor(root):
    with (root / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "functional.csv").open() as f:
        supp = list(csv.DictReader(f))
    assert len(rows) == 2*2*3*363 and len(supp) == 2*3*512
    results = []
    rng = np.random.default_rng(611)
    for label in ("best", "last"):
        for cost in COSTS:
            group = [r for r in rows if r["checkpoint"] == label and r["cost"] == cost]
            groups = {"synthetic": [r for r in group if r["suite"]=="synthetic"]}
            for name in ("FAO", "Celegans", "Drosophila"):
                groups[name] = [r for r in group if r["dataset"]==name]
            if label == "best":
                groups["GMM"] = [r for r in supp if r["cost"] == cost]
            for subset, values in groups.items():
                for metric in ("audc", "function" if subset == "GMM" else "cstar"):
                    arr = np.array([[[float(r[k+"_"+metric]) for k in ("ppo", "f")]
                                     for r in values if int(r["seed"]) == seed] for seed in SEEDS])
                    a,b = arr.mean((0,1))
                    paired = arr.mean(0)
                    lo = hi = ""
                    if len(paired) > 1:
                        size = 20 if subset == "synthetic" else len(paired)
                        groups_n = len(paired)//size
                        ids = rng.integers(size, size=(4000, groups_n, size)) + np.arange(groups_n)[None,:,None]*size
                        sample = paired[ids].mean((1,2))
                        lo,hi = np.percentile(100*(sample[:,1]/sample[:,0]-1), [2.5,97.5])
                    by_seed = arr.mean(1)
                    results.append(dict(checkpoint=label, cost=cost, dataset=subset, metric=metric,
                                        ppo=a, f_only=b, change_pct=100*(b/a-1), ci_low=lo, ci_high=hi,
                                        wins=int((by_seed[:,1]<by_seed[:,0]).sum()),
                                        **{str(s):100*(z/x-1) for s,(x,z) in zip(SEEDS,by_seed)}))
    write(root / "policy_summary.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    root = p.parse_args().root
    fixed(root)
    actor(root)
    if (root / "long/probe").is_dir():
        for cost in COSTS:
            for seed in SEEDS:
                name = f"{cost}_{seed}.npz"
                with np.load(root / "probe" / name) as a, np.load(root / "long/probe" / name) as b:
                    for k in ("y", "ids", "steps", "sizes"):
                        np.testing.assert_array_equal(a[k], b[k])
        fixed(root / "long")
