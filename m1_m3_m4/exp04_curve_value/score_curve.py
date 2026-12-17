"""Greedy policy test on the unchanged 1,600 communication graphs."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from curve_policy import FIELDS, GROUPS, SEEDS, ROOT, PREV, sha, read, evaluate
BASELINES={"E":"E"}
from md.model import MultiDismantler

SETS = [(f,n) for f in ('er','ba') for n in (30,40,50,100,200)]
ARCHIVE = PREV/'runs/main'


def folder(root,group,seed):
    if group in BASELINES:
        return ARCHIVE/BASELINES[group]/str(seed)
    return root/group/str(seed)


def check_archive():
    from score_def import check_archive as check_parent
    check_parent()
    manifest = json.loads((ARCHIVE/'sha256.json').read_text())
    assert str((ARCHIVE/'scores.csv').relative_to(ROOT)) in manifest
    for relative,expected in manifest.items():
        assert sha(ROOT/relative)==expected,relative
    print('Verified prior hashes, including E scores, policies, simulator and graphs:',len(manifest),flush=True)


def run(root):
    check_archive()
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = {(f,n):read(f'test_{n}_{f}') for f,n in SETS}
    mapping = {name:group for group,name in BASELINES.items()}
    with (root/'scores.csv').open('x',newline='') as out, (ARCHIVE/'scores.csv').open() as src:
        reader = csv.DictReader(src)
        assert reader.fieldnames == ['group','seed','checkpoint','update','id','family','N','rcf']
        writer = csv.DictWriter(out,fieldnames=reader.fieldnames)
        writer.writeheader()
        nbase=0
        for row in reader:
            if row['group'] in mapping:
                row['group'] = mapping[row['group']]
                writer.writerow(row)
                nbase+=1
        assert nbase == 9600
        for seed in SEEDS:
            for group in GROUPS:
                cache = {}
                for tag in ('best','last'):
                    source = folder(root,group,seed)/(tag+'.pt')
                    state = torch.load(source,weights_only=True,map_location='cpu')
                    cfg, rec = state['config'],state['metrics']
                    assert cfg['seed']==seed and cfg['group']==group and cfg['privileged']==list(FIELDS['E'])
                    update = rec['update']
                    if update not in cache:
                        start = time.monotonic()
                        net = MultiDismantler(cfg['dim'])
                        net.load_state_dict(state['model'],strict=True)
                        net = net.cuda().eval()
                        rows = []
                        for (f,n),batch in graphs.items():
                            scores = evaluate(net,batch).ravel()
                            assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
                            rows.extend(dict(id=f'test_{n}_{f}_{j}',family=f,N=n,rcf=float(r))
                                        for j,r in enumerate(scores))
                        assert len(rows)==1600
                        cache[update] = rows
                        print(group,seed,tag,update,np.mean([r['rcf'] for r in rows]),
                              round(time.monotonic()-start,2),flush=True)
                    writer.writerows(dict(group=group,seed=seed,checkpoint=tag,update=update,**r)
                                     for r in cache[update])
                    out.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',nargs='?',type=Path,default=Path('runs/main'))
    run(p.parse_args().root)
