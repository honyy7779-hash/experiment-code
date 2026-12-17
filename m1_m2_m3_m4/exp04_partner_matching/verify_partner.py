"""Audit PPO settings, cached sampling, fitted weights and matched test rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from partner_policy import (ROOT,HERE,ARCHIVE,SEEDS,GROUPS,PAIR,PartnerPolicy,PartnerEnv,
                            evaluate,read,check_sources,sha)
from train_partner import digest
from benchmark_partner import directory,history,load,PRIOR
from analyze_partner import ORDER, CONTRASTS
from infer_partner import Predictor


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_manifest(path):
    manifest = json.loads(path.read_text())
    for name, expected in manifest.items():
        assert sha(ROOT/name)==expected, name
    print('Checked',len(manifest),'files from',path.parent.parent.parent.name)


@torch.no_grad()
def verify_models(root):
    val = read('val_uv')
    torch.backends.cuda.matmul.allow_tf32 = True
    drift = 0.
    total = 0
    for seed in SEEDS:
        local = json.loads((directory(root,'local',seed)/'config.json').read_text())
        pair_initial = None
        for g in GROUPS:
            folder = directory(root,g,seed)
            cfg = json.loads((folder/'config.json').read_text())
            for k in local.keys()-{'out','group','gpu','parameters','initial_actor'}:
                assert cfg[k] == local[k], (g,seed,k)
            assert cfg['privileged'] is None and cfg['critic_parameters']==1217
            torch.manual_seed(seed)
            net = PartnerPolicy(g)
            assert digest(net.actor)==cfg['initial_actor']
            assert sum(p.numel() for p in net.actor.parameters()) == cfg['parameters']
            if g in PAIR:
                pair_initial = pair_initial or cfg['initial_actor']
                assert cfg['initial_actor']==pair_initial
            assert net.critic[0].in_features == 36
            for tag in ('best','last'):
                trained, saved = load(root,g,seed,tag)
                blocks = trained.actor.path_mix.split((32,32,32,1,1),1)
                assert tuple(int(p.norm()>0) for p in blocks)==(1,1,0,1,0)
                assert (trained.actor.couple.weight.norm(dim=0)>0).all()
                if g in PAIR:
                    for p,q in zip(net.actor.pairs.parameters(),trained.actor.pairs.parameters()):
                        assert (p-q.cpu()).norm()>0
                score = evaluate(trained.actor,val,g).mean()
                assert np.isfinite(score)
                drift = max(drift,abs(score-saved['rcf']))
                total += 1
                if tag=='best':
                    # Stateful inference can exactly reconstruct three observations without rewards.
                    env = PartnerEnv(tuple(t[:16] for t in val),g)
                    pred = Predictor(folder/'best.pt',env.edges,env.weights)
                    for _ in range(3):
                        a = trained.actor(env.edges,env.info(),env.observation()).argmax(1)
                        torch.testing.assert_close(pred(env.edges,env.info()),a)
                        env.step(a)
    print('Checked',total,'checkpoints, max validation drift',drift,flush=True)
    assert total==30 and drift<1e-6


def verify_results(root):
    tables = {}
    source = rows(root/'scores.csv')
    assert len(source)==67200
    for r in source:
        key = (r['group'],r['checkpoint'],int(r['seed']))
        table = tables.setdefault(key,{})
        assert r['id'] not in table
        table[r['id']] = float(r['rcf'])
    assert len(tables)==42 and all(len(t)==1600 for t in tables.values())
    old = [r for r in rows(ARCHIVE/'scores.csv') if r['group'] in PRIOR]
    assert source[:len(old)]==old
    for g in ORDER:
        for s in SEEDS:
            h=history(root,g,s)
            if min(h,key=lambda r:r['rcf'])['update']==2500:
                assert tables[g,'best',s]==tables[g,'last',s]
    def mean(g,tag):
        return np.array([sum(tables[g,tag,s].values())/1600 for s in SEEDS])
    means = rows(root/'means.csv')
    prior = {(r['group'],r['checkpoint'],r['subset']):r for r in rows(ARCHIVE/'means.csv')}
    assert len(means)==2*18*len(ORDER)
    for r in means:
        if r['group'] in PRIOR:
            ref = prior[r['group'],r['checkpoint'],r['subset']]
            for k in ('rcf',*map(str,SEEDS)):
                assert abs(float(r[k])-float(ref[k]))<1e-13
        if r['subset']=='all':
            assert abs(float(r['rcf'])-mean(r['group'],r['checkpoint']).mean())<1e-13
    contrasts = rows(root/'paired.csv')
    assert len(contrasts)==2*18*len(CONTRASTS)
    for r in contrasts:
        if r['subset']!='all':
            continue
        a,b = [mean(r[k],r['checkpoint']) for k in ('group','control')]
        assert abs(float(r['reduction_pct'])-100*(1-a.mean()/b.mean()))<1e-10
        np.testing.assert_allclose([float(r[str(s)]) for s in SEEDS],100*(1-a/b),atol=1e-10)
    assert len(rows(root/'probe.csv'))==45
    assert len(rows(root/"ring_logits.csv"))==21
    print('Checked all 67,200 scores, paired results, historical controls and frozen-policy probes.')


def archive(root):
    dest = root/'sha256.json'
    files = [*HERE.glob('*.py'),ROOT/'m2/exp04_partner_matching/matching.py',
             ARCHIVE/'sha256.json',HERE.parent/'exp03_path_controls/runs/main/sha256.json',
             ROOT/'m3/exp01_ppo/ppo.py',ROOT/'MultiDismantler/md/model.py',
             ROOT/'m1_m4/exp01_factorial/electric.py',ROOT/'m1_m4/exp01_factorial/core.py',
             ROOT/'m1_m3_m4/exp02_total_conductance_ppo/functional.py']
    files.extend(f for f in root.rglob('*') if f.suffix in ('.pt','.csv','.jsonl','.json','.png')
                 and f!=dest)
    manifest = {str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
    if dest.exists():
        assert json.loads(dest.read_text())==manifest
    else:
        dest.write_text(json.dumps(manifest,indent=2,sort_keys=True))
    print('Archived',len(manifest),'hashes.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    args = p.parse_args()
    check_sources()
    check_manifest(HERE.parent/'exp03_path_controls/runs/main/sha256.json')
    verify_models(args.root)
    verify_results(args.root)
    archive(args.root)
