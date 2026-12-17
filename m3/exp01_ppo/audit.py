"""Check saved configurations, baseline replay, budget alignment and paired summaries."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

from ppo import BASE, MultiDismantler
from summarize import ALGOS, COSTS, SEEDS


def readlog(folder):
    return [json.loads(row) for row in (folder / "train.jsonl").read_text().splitlines()]


def audit(root):
    for row in Path(__file__).with_name("baseline.sha256").read_text().splitlines():
        sha, filename = row.split()
        assert hashlib.sha256((BASE / filename).read_bytes()).hexdigest() == sha
    print("Baseline source and data hashes match.")
    for cost in COSTS:
        ref = readlog(BASE / "runs" / "main" / cost)
        current = readlog(root / "dqn" / "2026" / cost)
        for a, b in zip(ref[:2], [current[0], current[-1]]):
            for k in ("update", "episodes", "transitions", "epsilon", "val_audc", "val_cstar"):
                assert a[k] == b[k]
        for seed in SEEDS:
            for algo in ALGOS:
                folder = root / algo / str(seed) / cost
                cfg = json.loads((folder / "config.json").read_text())
                expected = dict(cost=cost, seed=seed, updates=2500, dim=32, parameters=7925,
                                batch=768, envs=500, validate_every=500, validation=512)
                assert all(cfg[k] == v for k, v in expected.items())
                logs = readlog(folder)
                for name in ["best", "last"] + (["episodes11000"] if algo == "ppo" else []):
                    ck = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
                    assert ck["config"] == cfg
                    MultiDismantler(32).load_state_dict(ck["model"], strict=True)
                    if algo == "ppo":
                        assert sum(t.numel() for t in ck["critic"].values()) == 1217
                    if name == "episodes11000":
                        assert ck["metrics"]["episodes"] == 11000
                    elif name == "best":
                        assert ck["metrics"] == min(logs, key=lambda r: r["val_audc"])
                    else:
                        assert ck["metrics"] == logs[-1] and logs[-1]["update"] == 2500
    print("DQN matches historical seed 2026 at 250 and 2500 updates for both costs.")
    print("All 12 configurations and 30 checkpoints verified.")
    with (root / "scores.csv").open() as file:
        scores = list(csv.DictReader(file))
    assert len(scores) == 363*2*2*3*3
    with (root / "summary.csv").open() as file:
        for row in csv.DictReader(file):
            if row["dataset"] != "synthetic":
                continue
            sub = [r for r in scores if r["suite"] == "synthetic" and
                   all(r[k] == row[k] for k in ("checkpoint", "cost"))]
            for algo in ALGOS:
                vals = [float(r[row["metric"]]) for r in sub if r["algorithm"] == algo]
                assert len(vals) == 1080
                np.testing.assert_allclose(float(row[algo]), np.mean(vals), rtol=1e-10)
            pct = 100 * (float(row["ppo"]) / float(row["dqn"]) - 1)
            np.testing.assert_allclose(float(row["change_pct"]), pct)
    print("All 13,068 test rows accounted for. Synthetic means and relative changes verified.")


if __name__ == "__main__":
    audit(Path(sys.argv[1] if len(sys.argv) > 1 else "runs"))
