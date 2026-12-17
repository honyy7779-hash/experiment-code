"""Independent checks of protocol, graph overlap, evaluation statistics and file digests."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from policy import (ROOT,HERE,TASK,POOL,SEEDS,GROUPS,WIDE,ActorCritic,Policy,
                    load_actor,read,evaluate,sha)
from train_attention import digest
from development import DEV,SETS,existing,key,read_dev
from status import history
from analyze import rows
from extend import select


def check_dev():
    seen=existing()
    index=[json.loads(line) for line in (DEV/'graphs.jsonl').read_text().splitlines()]
    mapping={r['id']:r['sha256'] for r in index}
    assert len(index)==len(mapping)==1600
    for f,n in SETS:
        a,v,w=read_dev(f,n,'cpu')
        assert (w>0).equal(a[:,0]) and (w==w.mT).all()
        assert v.all() and (a[:,0].sum((1,2))==6*n).all()
        assert not a.diagonal(dim1=-1,dim2=-2).any()
        for i,(g,alive) in enumerate(zip(a,v)):
            h=key(g,alive)
            assert h==mapping[f'dev_{n}_{f}_{i}'] and h not in seen
            seen.add(h)
    print('Checked 1,600 new topologies against original graph pools.',flush=True)


@torch.no_grad()
def check_models(root,groups,steps):
    val=read('val_uv')
    torch.backends.cuda.matmul.allow_tf32=True
    drift=0.
    count=0
    for seed in SEEDS:
        torch.manual_seed(seed)
        base=ActorCritic(32)
        wide=None
        for g in groups:
            folder=root/g/str(seed)
            cfg=json.loads((folder/'config.json').read_text())
            old=json.loads((TASK/'runs/main/standard'/str(seed)/'config.json').read_text())
            for k in old.keys()-{'out','gpu','initial_actor','parameters','group','updates'}:
                assert old[k]==cfg[k],(k,g,seed)
            assert (cfg['algorithm'],cfg['privileged'],cfg['updates'])==('standard PPO',None,steps)
            assert cfg['parameters']==7925+1024*(g in WIDE) and cfg['critic_parameters']==1217
            torch.manual_seed(seed)
            net=Policy(g)
            assert digest(net.actor)==cfg['initial_actor']
            for k,v in base.state_dict().items():
                assert torch.equal(v,net.state_dict()[k])
            if g in WIDE:
                wide=wide or cfg['initial_actor']
                assert cfg['initial_actor']==wide
            else:
                assert cfg['initial_actor']==old['initial_actor']
            h=history(root,g,seed)
            assert [r['update'] for r in h]==[250,*range(500,steps+1,500)]
            for tag in ('best','last'):
                ck=torch.load(folder/(tag+'.pt'),map_location='cpu',weights_only=True)
                row=min(h,key=lambda r:r['rcf']) if tag=='best' else h[-1]
                assert ck['metrics']==row and ck['config']==cfg
                net.critic.load_state_dict(ck['critic'])
                actor,_=load_actor(root,g,seed,tag)
                if g in WIDE:
                    assert (actor.channel.weight.cpu()-net.actor.channel.weight).norm()>0
                score=evaluate(actor,val).mean()
                assert np.isfinite(score)
                drift=max(drift,abs(score-row['rcf']))
                count+=1
    print(steps,'steps, verified',count,'checkpoints. Max validation drift',drift,flush=True)
    assert drift<1e-6


def check_scores(root,groups):
    tables={}
    for r in rows(root/'scores.csv'):
        key=(r['checkpoint'],r['group'],r['seed'])
        d=tables.setdefault(key,{})
        assert r['id'] not in d
        d[r['id']]=float(r['rcf'])
    assert len(tables)==len(groups)*6 and all(len(d)==1600 for d in tables.values())
    for g in groups:
        for s in SEEDS:
            h=history(root,g,s)
            if min(h,key=lambda r:r['rcf'])==h[-1]:
                assert tables['best',g,str(s)]==tables['last',g,str(s)]
    ix={}
    for r in rows(root/'means.csv'):
        tag,g,sub=r['checkpoint'],r['group'],r['subset']
        if sub!='all':
            continue
        means=np.array([np.mean(list(tables[tag,g,str(s)].values())) for s in SEEDS])
        np.testing.assert_allclose([float(r[str(s)]) for s in SEEDS],means,atol=1e-13,rtol=0)
        assert abs(means.mean()-float(r['rcf']))<1e-13
        ix[tag,g]=means
    for r in rows(root/'paired.csv'):
        if r['subset']!='all':
            continue
        a,b=[ix[r['checkpoint'],r[k]] for k in ('group','control')]
        assert abs(100*(1-a.mean()/b.mean())-float(r['reduction_pct']))<1e-10
        np.testing.assert_allclose([float(r[str(s)]) for s in SEEDS],100*(1-a/b),atol=1e-10)
    print('Verified',len(tables)*1600,'greedy score rows and matched overall contrasts.',flush=True)


def audit(root):
    torch.set_num_threads(1)
    parent=TASK/'runs/main/sha256.json'
    old=json.loads(parent.read_text())
    for f,h in old.items():
        assert sha(ROOT/f)==h,f
    print('Verified',len(old),'archived dependencies and baseline files.',flush=True)
    check_dev()
    check_models(root,GROUPS,2500)
    check_scores(root,GROUPS)
    choice=select(root)
    assert json.loads((root/'selection.json').read_text())==choice
    if choice['extend']:
        groups=('N0',choice['nominee'])
        matches=0
        for g in groups:
            for seed in SEEDS:
                f=Path(g)/str(seed)
                a,b=[torch.load(p,map_location='cpu',weights_only=True)
                     for p in (root/'extended'/f/'mid.pt',root/f/'last.pt')]
                matches+=int(all(torch.equal(v,b[part][k]) for part in ('model','critic')
                                 for k,v in a[part].items()))
        print('Bitwise reproduction of initial 2,500 steps (actor and critic):',matches,'of 6',flush=True)
        check_models(root/'extended',groups,5000)
        check_scores(root/'extended',groups)
    old_ring=rows(ROOT/'m2/exp05_cycle_probe/results.csv')
    for r in rows(root/'exact.csv'):
        if r['kind']!='ring':
            continue
        ref=next(v for v in old_ring if v['data_ring']==r['case'] and v['node']==r['node'])
        assert abs(float(r['rcf_given_first'])-float(ref['optimal_rcf_given_first']))<1e-12
    for k,n in dict(small=196*21,limited=96*21,frozen=12*21,fixed_gate=21,timing=63,
                    gates=3*3*(4+3*3)).items():
        assert len(rows(root/(k+'.csv')))==n,k
    print('Verified diagnostic coverage and previous duplex ring solutions.',flush=True)
    files=[*HERE.glob('*.py'),ROOT/'m2/exp06_node_attention/attention.py',parent,
           ROOT/'m1/md/graphs.py',POOL/'prepare.py',POOL/'check.py',*DEV.glob('*')]
    manifest=root/'sha256.json'
    files.extend(p for p in root.rglob('*') if p.suffix in ('.pt','.csv','.png','.jsonl','.json') and p!=manifest)
    hashes={str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
    if manifest.exists():
        assert json.loads(manifest.read_text())==hashes
    else:
        manifest.write_text(json.dumps(hashes,indent=2,sort_keys=True))
    print('Verified archive entries',len(hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    audit(p.parse_args().root)
