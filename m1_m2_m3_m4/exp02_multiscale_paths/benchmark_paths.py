"""Greedy matched tests on fixed M1 graphs, and feature sensitivity on validation."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from path_policy import (SEEDS, GROUPS, OLD, ROOT, PathEnv, PathActor, read, evaluate, sha)

SETS = [(family, n) for family in ('er', 'ba') for n in (30, 40, 50, 100, 200)]


def verify_baseline():
    archive = json.loads((OLD/'sha256.json').read_text())
    for rel, expected in archive.items():
        if sha(ROOT/rel) != expected:
            raise RuntimeError(f'Baseline archive mismatch: {rel}')
    print('Verified baseline archive entries:', len(archive), flush=True)


def load_actor(file):
    state = torch.load(file, weights_only=True, map_location='cpu')
    cfg = state['config']
    assert cfg['privileged'] is None and cfg['algorithm'] == 'standard PPO'
    actor = PathActor(cfg['dim'])
    actor.load_state_dict(state['model'])
    return actor.cuda().eval(), cfg, state['metrics']['update']


@torch.no_grad()
def sensitivity(root):
    graphs = read('val_uv')
    env = PathEnv(graphs)
    x = env.observation()
    n = env.edges.size(-1)
    unweighted = PathEnv((*graphs[:2], torch.ones_like(graphs[2])))
    unit = unweighted.observation()
    assert torch.equal(unweighted.edges, env.edges)
    with (root/'sensitivity.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed', 'intervention', 'graphs', 'changed', 'mean_abs_logit_delta'])
        for s in SEEDS:
            actor, _, _ = load_actor(root/'full'/str(s)/'best.pt')
            def predict(paths):
                return actor(env.edges, env.info(), paths)
            ref = predict(x)
            for label, rows in [('W', slice(0,n)), ('T', slice(n,2*n)), ('residual', slice(2*n,3*n)),
                                ('relay', -2), ('reach', -1), ('global', 'global'),
                                ('unit_control', None)]:
                if rows is None:
                    z = unit
                else:
                    z = x.clone()
                    if label == 'global':
                        z[:,:,2*n:3*n] = 0
                        z[:,:,-1] = 0
                    else:
                        z[:,:,rows] = 0
                q = predict(z)
                delta = (ref[env.alive]-q[env.alive]).abs().mean()
                writer.writerow([s, label, len(x), int((ref.argmax(1)!=q.argmax(1)).sum()), float(delta)])


@torch.no_grad()
def run(root):
    verify_baseline()
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = {(f,n):read(f'test_{n}_{f}') for f,n in SETS}
    with (root/'scores.csv').open('x', newline='') as file, (OLD/'scores.csv').open() as old:
        reader = csv.DictReader(old)
        writer = csv.DictWriter(file, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if row['group']=='standard')
        for group in GROUPS:
            for seed in SEEDS:
                cache = {}
                for tag in ('best','last'):
                    actor, cfg, update = load_actor(root/group/str(seed)/(tag+'.pt'))
                    assert (cfg['group'], cfg['seed']) == (group, seed)
                    if update not in cache:
                        start = time.monotonic()
                        rows = []
                        for (family,n),batch in graphs.items():
                            score = evaluate(actor, batch, group)
                            assert np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
                            rows.extend(dict(id=f'test_{n}_{family}_{i}', family=family, N=n, rcf=float(v))
                                        for i,v in enumerate(score))
                        assert len(rows) == 1600
                        cache[update] = rows
                        print(group, seed, tag, update, np.mean([r['rcf'] for r in rows]),
                              round(time.monotonic()-start,2), flush=True)
                    writer.writerows(dict(group=group, seed=seed, checkpoint=tag, update=update, **r)
                                     for r in cache[update])
                    file.flush()
    sensitivity(root)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    run(p.parse_args().root)
