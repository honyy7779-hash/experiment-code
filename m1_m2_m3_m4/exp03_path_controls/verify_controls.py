"""Audit pre-existing scores, model capacities, selected checkpoints and paired statistics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from control_policy import (ROOT, HERE, SEEDS, OLD, ARCHIVE, GROUPS, ACTIVE, FEATURES,
                            ActorCritic, make_policy, evaluate, digest, read, sha, check_sources)
from benchmark_controls import load, directory, history
from test_controls import BLOCKS
from analyze_controls import ORDER


@torch.no_grad()
def verify_models(root):
    val = read('val_uv')
    torch.backends.cuda.matmul.allow_tf32 = True
    checks = 0
    drift = 0.
    for seed in SEEDS:
        torch.manual_seed(seed)
        base = ActorCritic(32)
        original = json.loads((directory(root,'A',seed)/'config.json').read_text())
        local = json.loads((directory(root,'E',seed)/'config.json').read_text())
        assert original['initial_actor']==digest(base.actor)
        for g in ORDER:
            folder = directory(root,g,seed)
            cfg = json.loads((folder/'config.json').read_text())
            for key in original.keys()-{'out','gpu','group','parameters','initial_actor'}:
                assert cfg[key]==original[key], (seed,g,key)
            assert cfg['privileged'] is None and cfg['critic_parameters']==1217
            if g not in GROUPS:
                continue
            torch.manual_seed(seed)
            start = make_policy(g)
            assert cfg['active_parameters']==ACTIVE[g] and cfg['inputs']==FEATURES[g]
            assert cfg['parameters']==sum(p.numel() for p in start.actor.parameters())
            assert digest(start.actor)==cfg['initial_actor']
            if g != 'G':
                assert local['initial_actor']==cfg['initial_actor']
            for key,value in base.state_dict().items():
                assert torch.equal(value,start.state_dict()[key]),key
            assert start.critic[0].in_features==36
            for tag in ('best','last'):
                net, row = load(root,g,seed,tag)
                if g=='G':
                    # Both layers must learn. A disconnected or permanently zero branch fails.
                    for p0,p1 in zip(start.actor.expand.parameters(),net.actor.expand.parameters()):
                        assert (p0-p1.cpu()).norm()>0
                    assert cfg['parameters']==ACTIVE['E']
                else:
                    blocks = net.actor.path_mix.split((32,32,32,1,1),1)
                    assert tuple(int(p.norm()>0) for p in blocks)==BLOCKS[g]
                    assert 7925+sum(p.numel() for p in blocks if p.norm()>0)==ACTIVE[g]
                v = evaluate(net.actor,val,g).mean()
                assert np.isfinite(v)
                drift = max(drift,abs(v-row['rcf']))
                checks += 1
    assert checks==24 and drift<1e-6
    print('Verified matched PPO, shared weights, trained blocks and', checks,
          'checkpoints. Max validation drift:', drift, flush=True)


def verify_results(root):
    def rows(path):
        with path.open() as f:
            return list(csv.DictReader(f))
    scores = rows(root/'scores.csv')
    assert len(scores)==76800
    tables = {}
    for r in scores:
        key = (r['group'], r['checkpoint'], int(r['seed']))
        t = tables.setdefault(key,{})
        assert r['id'] not in t
        t[r['id']] = float(r['rcf'])
    assert len(tables)==48 and all(len(v)==1600 for v in tables.values())
    for g in ORDER:
        for seed in SEEDS:
            h = history(root,g,seed)
            if min(h,key=lambda r:r['rcf'])['update']==2500:
                assert tables[g,'best',seed]==tables[g,'last',seed]
    # Check all reused aggregate and subgroup means independently against the release.
    prior = {(r['checkpoint'], r['subset'], r['group']):r for r in rows(ARCHIVE/'means.csv')}
    names = dict(A='standard', B='direct', E='local', F='full')
    means = rows(root/'means.csv')
    assert len(means)==288
    for r in means:
        if r['group'] in names:
            old = prior[r['checkpoint'],r['subset'],names[r['group']]]
            for k in ('rcf',*map(str,SEEDS)):
                assert abs(float(r[k])-float(old[k]))<1e-14
    def average(g,tag):
        return np.mean([sum(tables[g,tag,s].values())/1600 for s in SEEDS])
    for r in rows(root/'paired.csv'):
        if r['subset']=='all':
            target = average(r['group'],r['checkpoint'])
            control = average(r['control'],r['checkpoint'])
            assert abs(float(r['reduction_pct'])-100*(1-target/control))<1e-10
    for tag in ('best','last'):
        eff = {r['effect']:float(r['rcf_gain']) for r in rows(root/'factorial.csv')
               if r['subset']=='all' and r['checkpoint']==tag}
        b,c,d,e = (average(g,tag) for g in 'BCDE')
        np.testing.assert_allclose([eff['T_average']+eff['q_average'],eff['interaction']],
                                   [b-e,c+d-b-e],atol=1e-14)
    print('Verified 76,800 graph scores, old summary matches, paired reductions and interactions.')


def archive(root):
    files = [*HERE.glob('*.py'),ROOT/'m2/exp03_path_controls/controls.py',
             OLD/'sha256.json', ARCHIVE/'sha256.json']
    dest = root/'sha256.json'
    files.extend(f for f in root.rglob('*') if f.suffix in ('.pt','.csv','.jsonl','.json','.png')
                 and f!=dest)
    manifest = {str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
    if dest.exists():
        assert json.loads(dest.read_text())==manifest
    else:
        dest.write_text(json.dumps(manifest,indent=2,sort_keys=True))
    print('Experiment hashes:',len(manifest))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    args = p.parse_args()
    check_sources()
    verify_models(args.root)
    verify_results(args.root)
    archive(args.root)
