"""Score each new policy on the original weighted graphs and join the four controls."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from control_policy import (GROUPS, PRIOR, OLD, ARCHIVE, SEEDS, make_policy, evaluate,
                            read, check_sources)
from benchmark_paths import SETS

COLUMNS = ['group', 'seed', 'checkpoint', 'update', 'id', 'family', 'N', 'rcf']


def directory(root, group, seed):
    if group in PRIOR:
        return (OLD if group == 'A' else ARCHIVE)/PRIOR[group]/str(seed)
    return root/group/str(seed)


def history(root, group, seed):
    folder = directory(root, group, seed)
    h = list(map(json.loads, (folder/'train.jsonl').read_text().splitlines()))
    assert [r['update'] for r in h] == [250,500,1000,1500,2000,2500]
    return h


def load(root, group, seed, tag):
    folder = directory(root, group, seed)
    h = history(root, group, seed)
    row = min(h, key=lambda r:r['rcf']) if tag == 'best' else h[-1]
    ck = torch.load(folder/(tag+'.pt'), weights_only=True, map_location='cpu')
    assert ck['metrics'] == row and ck['config'] == json.loads((folder/'config.json').read_text())
    assert (ck['config']['group'], ck['config']['seed']) == (group, seed)
    net = make_policy(group)
    net.actor.load_state_dict(ck['model'])
    net.critic.load_state_dict(ck['critic'])
    return net.cuda().eval(), row


@torch.no_grad()
def score(root, group, graphs):
    dest = root/group/'scores.csv'
    with dest.open('x', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(COLUMNS)
        for seed in SEEDS:
            cache = {}
            for tag in ('best', 'last'):
                net, row = load(root, group, seed, tag)
                step = row['update']
                if step not in cache:
                    start = time.monotonic()
                    rows = []
                    for (family, n), batch in graphs.items():
                        values = evaluate(net.actor, batch, group)
                        assert np.isfinite(values).all() and ((values>=0) & (values<=1)).all()
                        rows.extend([f'test_{n}_{family}_{i}', family, n, float(v)]
                                    for i,v in enumerate(values))
                    assert len(rows) == 1600
                    cache[step] = rows
                    print(group, seed, tag, step, np.mean([r[-1] for r in rows]),
                          round(time.monotonic()-start,2), flush=True)
                out.writerows([group, seed, tag, step, *r] for r in cache[step])
                stream.flush()


def combine(root):
    labels = {v:k for k,v in PRIOR.items()}
    with (root/'scores.csv').open('x', newline='') as dest:
        out = csv.DictWriter(dest, fieldnames=COLUMNS)
        out.writeheader()
        with (ARCHIVE/'scores.csv').open() as old:
            for r in csv.DictReader(old):
                r['group'] = labels[r['group']]
                out.writerow(r)
        for group in GROUPS:
            with (root/group/'scores.csv').open() as f:
                for r in csv.DictReader(f):
                    assert r['group'] == group
                    out.writerow(r)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    p.add_argument('--groups', choices=GROUPS, nargs='+')
    p.add_argument('--combine-only', action='store_true')
    args = p.parse_args()
    check_sources()
    if not args.combine_only:
        torch.backends.cuda.matmul.allow_tf32 = False
        graphs = {(f,n):read(f'test_{n}_{f}') for f,n in SETS}
        for g in (args.groups or GROUPS):
            score(args.root, g, graphs)
    if args.combine_only or not args.groups:
        combine(args.root)
