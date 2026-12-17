"""Frozen policies on the same M1 communication graphs, scored with M4."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from joint import ROOT, M3, GROUPS, SEEDS, METRICS, evaluate, read, sha
from md.model import MultiDismantler

SETS = [(family,n) for family in ('er','ba') for n in (30,40,50,100,200)]


def references(root):
    for seed in SEEDS:
        for group in GROUPS:
            for tag in ('best','last'):
                yield group, seed, tag, root/group/str(seed)/(tag+'.pt')
        yield 'transfer', seed, 'best', M3/'runs/f_only'/str(seed)/'unit/best.pt'
    yield 'original', 2026, 'best', ROOT/'MultiDismantler/runs/main/unit/best.pt'


def run(root):
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = {(f,n):read(f'test_{n}_{f}') for f,n in SETS}
    cache = {}
    with (root/'scores.csv').open('x', newline='') as file:
        w = csv.writer(file)
        w.writerow(['group','seed','checkpoint','update','id','family','N',*METRICS])
        for group, seed, tag, source in references(root):
            state = torch.load(source, weights_only=True, map_location='cpu')
            cfg, rec = state['config'], state['metrics']
            assert cfg['seed'] == seed and cfg['cost'] == 'unit'
            net = MultiDismantler(cfg['dim'])
            net.load_state_dict(state['model'], strict=True)
            net = net.cuda().eval()
            key = (group,seed,rec['update'])
            if key not in cache:
                start = time.monotonic()
                rows = []
                for (family,n), batch in graphs.items():
                    values = evaluate(net, batch)
                    rows.extend([[f'test_{n}_{family}_{j}',family,n,*r] for j,r in enumerate(values)])
                assert len(rows)==1600
                scores = np.array([r[3:] for r in rows])
                np.testing.assert_allclose(scores[:,2], scores[:,:2].mean(1))
                print(group, seed, tag, rec['update'], scores.mean(0), round(time.monotonic()-start,2), flush=True)
                cache[key] = rows
            w.writerows([[group,seed,tag,rec['update'],*r] for r in cache[key]])
            file.flush()
    manifest = {str(p.relative_to(ROOT)):sha(p) for p in dependencies(root)}
    (root/'sha256.json').write_text(json.dumps(manifest, indent=2))


def dependencies(root):
    import joint
    common = ROOT/'m1_m4/exp01_factorial'
    for source in [Path(__file__).resolve(), Path(joint.__file__).resolve(),
                   ROOT/'MultiDismantler/md/model.py', ROOT/'MultiDismantler/md/env.py',
                   ROOT/'m1/md/graphs.py', ROOT/'m1/md/devices.cu',
                   M3/'asymmetric.py', M3.parent/'exp01_ppo/ppo.py',
                   joint.M4/'run.py', common/'core.py', common/'electric.py', common/'prepare.py']:
        yield source
    for key in ['train_uv','val_uv']+[f'test_{n}_{f}' for f,n in SETS]:
        for ext in ('.jsonl','.pt'):
            yield common/'data'/(key+ext)
    for _,_,_,file in references(root):
        yield file.resolve()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', nargs='?', type=Path, default=Path('runs/main'))
    run(p.parse_args().root)
