"""Greedy evaluation, matched E control and a frozen-input intervention."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from node_policy import (SEEDS, PREVIOUS, ROOT, NodeActor, CriticSignals,
                         evaluate, read, sha, node_conductance)

SETS=[(f,n) for f in ('er','ba') for n in (30,40,50,100,200)]
OLD=PREVIOUS/'runs/main'


def check_previous():
    for file in [OLD/'sha256.json',PREVIOUS.parent/'exp02_total_conductance_ppo/runs/main/sha256.json']:
        archive=json.loads(file.read_text())
        for rel,digest in archive.items():
            assert sha(ROOT/rel)==digest,rel
        print('Verified',len(archive),'entries from',file.parent,flush=True)


@torch.no_grad()
def run(root):
    check_previous()
    torch.backends.cuda.matmul.allow_tf32=False
    graphs={(f,n): read(f'test_{n}_{f}') for f,n in SETS}
    env=CriticSignals(*read('val_uv'))
    x=node_conductance(env.current)
    unit=CriticSignals(env.edges,env.alive,torch.ones_like(env.weights))
    x_unit=node_conductance(unit.current)
    assert torch.equal(unit.edges,env.edges)
    with (root/'scores.csv').open('x',newline='') as out,(OLD/'scores.csv').open() as prior, (root/'sensitivity.csv').open('x',newline='') as sensitivity:
        cols=['group','seed','checkpoint','update','id','family','N','rcf']
        w=csv.DictWriter(out,fieldnames=cols)
        w.writeheader()
        a=csv.writer(sensitivity)
        a.writerow(['seed','graphs','zero_input_changes','unit_control_weight_changes','new_column_norm'])
        for r in csv.DictReader(prior):
            if r['group']=='E':
                w.writerow(r)
        for seed in SEEDS:
            cache={}
            for tag in ('best','last'):
                state=torch.load(root/'node'/str(seed)/(tag+'.pt'),weights_only=True,map_location='cpu')
                actor=NodeActor().cuda().eval()
                actor.load_state_dict(state['model'])
                update=state['metrics']['update']
                if tag=='best':
                    normal=actor(env.edges,env.info(),x).argmax(1)
                    zero=actor(env.edges,env.info(),torch.zeros_like(x)).argmax(1)
                    unweighted=actor(env.edges,env.info(),x_unit).argmax(1)
                    a.writerow([seed,len(x),int((normal!=zero).sum()),int((normal!=unweighted).sum()),
                                float(actor.initial.weight[:,2].norm())])
                    sensitivity.flush()
                for mode in (['node','disabled'] if tag=='best' else ['node']):
                    key=(update,mode)
                    if key not in cache:
                        rows=[]
                        for (family,n),batch in graphs.items():
                            score=evaluate(actor,batch,disable=mode=='disabled').ravel()
                            assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
                            rows.extend(dict(id=f'test_{n}_{family}_{i}',family=family,N=n,rcf=float(v))
                                        for i,v in enumerate(score))
                        assert len(rows)==1600
                        cache[key]=rows
                    w.writerows(dict(group=mode,seed=seed,checkpoint=tag,update=update,**r)
                                for r in cache[key])
                    out.flush()
                    print(seed,mode,tag,update,np.mean([r['rcf'] for r in cache[key]]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    run(p.parse_args().root)
