"""Independent checks of protocol, graph overlap, evaluation statistics and file digests."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from policy import (ROOT,HERE,TASK,POOL,SEEDS,GROUPS,LOCAL,ActorCritic,Policy,
                    load_actor,read,evaluate,sha,PREV,SETS,read_dev)
from train_coverage import digest
from status import history
from analyze import rows,FACTORS
from structure import write

DEV=PREV/'runs/dev'
def key(adj,alive):
    import hashlib
    return hashlib.sha256(adj[:,alive][:,:,alive].contiguous().numpy().tobytes()).hexdigest()


def check_dev():
    seen=set()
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
    print('Checked 1,600 new topologies against the verified experiment 06 index.',flush=True)


@torch.no_grad()
def check_models(root,groups,steps):
    val=read('val_uv')
    torch.backends.cuda.matmul.allow_tf32=True
    drift=0.
    count=0
    for seed in SEEDS:
        torch.manual_seed(seed)
        base=ActorCritic(32)
        common_hash=None
        for g in groups:
            folder=root/g/str(seed)
            cfg=json.loads((folder/'config.json').read_text())
            old=json.loads((TASK/'runs/main/standard'/str(seed)/'config.json').read_text())
            for k in old.keys()-{'out','gpu','inputs','initial_actor','parameters','group','updates'}:
                assert old[k]==cfg[k],(k,g,seed)
            assert (cfg['algorithm'],cfg['privileged'],cfg['updates'])==('standard PPO',None,steps)
            assert cfg['critic_parameters']==1217
            torch.manual_seed(seed)
            net=Policy(g)
            assert digest(net.actor)==cfg['initial_actor']
            for k,v in base.state_dict().items():
                assert torch.equal(v,net.state_dict()[k])
            assert cfg['parameters']==sum(p.numel() for p in net.actor.parameters())
            if g in tuple('BCDEFG'):
                common_hash=common_hash or cfg['initial_actor']
                assert cfg['initial_actor']==common_hash
            h=history(root,g,seed)
            assert [r['update'] for r in h]==[250,*range(500,steps+1,500)]
            for tag in ('best','last'):
                ck=torch.load(folder/(tag+'.pt'),map_location='cpu',weights_only=True)
                row=min(h,key=lambda r:r['rcf']) if tag=='best' else h[-1]
                assert ck['metrics']==row and ck['config']==cfg
                net.critic.load_state_dict(ck['critic'])
                actor,_=load_actor(root,g,seed,tag)
                if g in tuple('BCDEFG')+('BQ','CQ'):
                    assert actor.out.weight.norm()>0
                if g in ('Q','BQ','CQ'):
                    assert actor.q_out.weight.norm()>0
                if g in LOCAL:
                    assert actor.path_mix.norm()>0 and not actor.path_mix[:,64:96].count_nonzero()
                    assert not actor.path_mix[:,-1].count_nonzero()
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
    parent=PREV/'runs/main/sha256.json'
    old=json.loads(parent.read_text())
    for f,h in old.items():
        assert sha(ROOT/f)==h,f
    print('Verified',len(old),'archived dependencies and baseline files.',flush=True)
    check_dev()
    check_models(root,GROUPS,2500)
    check_scores(root,GROUPS)
    old07=HERE.parent/'exp07_relation_attention'
    manifest07=old07/'runs/main/sha256.json'
    digests=json.loads(manifest07.read_text())
    for f,h in digests.items():
        assert sha(ROOT/f)==h,f
    for line in (old07/'probes/extent.sha256').read_text().splitlines():
        digest,file=line.split()
        assert sha(old07/file)==digest
    print('Verified',len(digests),'experiment 07 entries and its supplemental probes.')
    for group,oldname in [('A','N0'),('B','R0'),('E','R0h')]:
        for seed in SEEDS:
            for tag in ('best.pt','last.pt'):
                new,prev=[torch.load(p/str(seed)/tag,map_location='cpu',weights_only=True)
                          for p in (root/group,old07/'runs/main'/oldname)]
                assert all(v.equal(prev[k][name]) for k in ('model','critic') for name,v in new[k].items())
        print('Exact retraining match', group,oldname)
    for k,n in dict(frozen=66,frozen_graphs=66*512,frozen_summary=8,timing=108,
                    association=18,deletions=52766,factorial=360).items():
        assert len(rows(root/(k+'.csv')))==n,k
    lookup={(r['checkpoint'],r['subset'],r['group']):r for r in rows(root/'means.csv')}
    for r in rows(root/'factorial.csv'):
        for key,result in [('rcf','reduction')]+[(str(s),str(s)) for s in SEEDS]:
            a,b,c,d=[float(lookup[r['checkpoint'],r['subset'],g][key]) for g in FACTORS[r['design']]]
            expected={'first':((a-b)+(c-d))/2,'second':((a-c)+(b-d))/2,'interaction':(c-d)-(a-b)}
            assert abs(expected[r['term']]-float(r[result]))<1e-12
    frozen={}
    for r in rows(root/'frozen_graphs.csv'):
        key=(r['seed'],r['mode'],r['draw'])
        graphs=frozen.setdefault(key,{})
        assert int(r['graph']) not in graphs
        graphs[int(r['graph'])]=float(r['rcf'])
    assert len(frozen)==66
    for r in rows(root/'frozen.csv'):
        data=frozen[r['seed'],r['mode'],r['draw']]
        assert set(data)==set(range(512))
        assert abs(np.mean(list(data.values()))-float(r['rcf']))<1e-12
    for r in rows(root/'frozen_summary.csv'):
        def get(mode):
            return np.array([np.mean([list(g.values()) for (seed,m,_),g in frozen.items()
                                      if seed==str(s) and m==mode]) for s in SEEDS])
        obs,ref=get(r['mode']),get('base')
        assert abs(obs.mean()-float(r['rcf']))<1e-12
        assert abs(100*(obs.mean()/ref.mean()-1)-float(r['increase_pct']))<1e-10
        np.testing.assert_allclose(100*(obs/ref-1),[float(r[str(s)]) for s in SEEDS],atol=1e-10,rtol=0)
    print('Verified diagnostic coverage and paired designs.')
    files=[*HERE.glob('*.py'),ROOT/'m2/exp08_coverage_relay/coverage_actor.py',HERE/'run.sh',
           ROOT/'m2/exp02_multiscale_paths/path_actor.py',ROOT/'m2/exp07_relation_attention/relation.py',
           ROOT/'m3/exp01_ppo/ppo.py',TASK/'functional.py',POOL/'electric.py',
           POOL/'data/train_uv.pt',POOL/'data/val_uv.pt',parent,manifest07,old07/'probes/extent.sha256',*DEV.glob('*')]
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
