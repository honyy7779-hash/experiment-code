"""Cross-check every saved communication trajectory on CPU, then check checkpoints."""
import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from benchmark import BASE, ROOT, COSTS, FAMILIES, POLICIES, SIZES, DEGREES, REPLICATES
from md.model import MultiDismantler


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weights(run, kinds, costs):
    table = []
    assert digest(ROOT/'md/model.py') == digest(BASE/'md/model.py')
    fields = ['seed', 'dim', 'batch', 'envs', 'collect_every', 'capacity', 'target_every',
              'validate_every', 'validation', 'lr', 'eager', 'parameters', 'cost']
    for cost in costs:
        folder = BASE / 'runs/main' / cost
        config = json.loads((folder/'config.json').read_text())
        for kind in ['baseline',*kinds]:
            path = folder if kind == 'baseline' else run/kind/cost
            logs = [json.loads(l) for l in (path/'train.jsonl').read_text().splitlines()]
            actual = logs[-1]['update']
            budget = json.loads((path/'config.json').read_text())['updates']
            assert 0 < actual <= budget
            assert [r['update'] for r in logs] == sorted({min(250,actual),*range(2500,actual,2500),actual})
            assert logs[-1]['episodes'] == 1500 + 500*((actual-1)//125)
            if kind == 'baseline' or run.resolve() == (ROOT / 'runs/main').resolve():
                assert actual == budget == 100000
            for label, expected in [('best',min(logs,key=lambda d:d['val_audc'])),('last',logs[-1])]:
                p = path/(label+'.pt')
                ck = torch.load(p, map_location='cpu', weights_only=True)
                assert all(ck['config'][k] == config[k] for k in fields)
                assert ck['metrics'] == expected
                net = MultiDismantler()
                net.load_state_dict(ck['model'],strict=True)
                assert all(torch.isfinite(x).all() for x in net.parameters())
                assert sum(x.numel() for x in net.parameters() if x.requires_grad) == 7925
                table.append(dict(kind=kind,cost=cost,label=label,update=expected['update'],
                                  parameters=7925,sha256=digest(p)))
    return table


def replay(task):
    lib, path, graph, n, cost, policy, expected = task
    with np.load(path, allow_pickle=False) as z:
        assert z['checkpoint'] == expected, str(path)
        a, r, l, prices, scores = [z[k] for k in ['actions','ranks','live','costs','scores']]
    assert (a.shape[1], *scores.shape) == (REPLICATES,REPLICATES,2)
    assert r.shape == l.shape == (len(a)+1,REPLICATES)
    assert np.all(np.isfinite(prices)) and np.all(np.isfinite(scores))
    counts = (a>=0).sum(0)
    out = np.zeros_like(scores,dtype='float64')
    for i,steps in enumerate(counts):
        assert (a[steps:,i] == -1).all() and (prices[steps:,i] == 0).all()
        assert (r[steps:,i] == r[steps,i]).all() and (l[steps:,i] == l[steps,i]).all()
        arrays = [np.ascontiguousarray(x[:,i],dtype=np.int32) for x in (a,r,l)]
        arrays.append(np.ascontiguousarray(prices[:,i],dtype=np.float64))
        edges = graph[i]
        code = lib.check(n,len(edges),edges.ctypes.data,int(steps),*(x.ctypes.data for x in arrays),
                         int(cost=='unit'),out[i].ctypes.data)
        assert code == 0,(path,i,code)
    np.testing.assert_allclose(scores,out,rtol=2e-6,atol=1e-7)
    return int(counts.sum()), float(np.abs(out-scores).max())


def audit(run,kinds,costs,policies):
    models = weights(run,kinds if 'm1' in policies else [],costs)
    checkpoints = {(d['kind'],d['cost']):d['sha256'] for d in models if d['label']=='best'}
    with tempfile.TemporaryDirectory() as d:
        lib_path = Path(d)/'replay.so'
        subprocess.run(['g++','-std=c++14','-O3','-fPIC','-shared',str(ROOT/'tests/replay.cpp'),
                        '-o',str(lib_path)], check=True)
        lib = ctypes.CDLL(str(lib_path))
        ptr,it = ctypes.c_void_p,ctypes.c_int
        lib.check.argtypes = [it,it,ptr,it,ptr,ptr,ptr,ptr,it,ptr]
        lib.check.restype = it
        tasks = []
        for kind in kinds:
            for n in SIZES:
                for k in DEGREES:
                    tag = f'{kind}_{n}_{k}'
                    with np.load(run/'graphs'/(tag+'.npz')) as z:
                        idx = z['indices']
                        graph = [np.ascontiguousarray(idx[1:,idx[0]==j].T,dtype=np.int32)
                                 for j in range(REPLICATES)]
                    for cost in costs:
                        for policy in policies:
                            expected = checkpoints[kind if policy=='m1' else 'baseline',cost]
                            path = run/'communication'/f'{tag}_{cost}_{policy}.npz'
                            tasks.append((lib,path,graph,n,cost,policy,expected))
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(replay,tasks))
    report = dict(trajectories=len(tasks)*REPLICATES, actions=sum(x[0] for x in results),
                  max_absolute_error=max(x[1] for x in results), checkpoints=models,
                  model_source_sha256=digest(ROOT/'md/model.py'))
    print(json.dumps(report,indent=2))
    if tuple(kinds)==FAMILIES and tuple(costs)==COSTS and set(policies)==set(POLICIES):
        (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('runs/main'))
    parser.add_argument('--kinds',choices=FAMILIES,nargs='+',default=FAMILIES)
    parser.add_argument('--costs',choices=COSTS,nargs='+',default=COSTS)
    parser.add_argument('--policies',choices=POLICIES,nargs='+',default=POLICIES)
    args = parser.parse_args()
    audit(args.run,args.kinds,args.costs,args.policies)
