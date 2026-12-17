"""Paired experiments on fresh communication graphs and the baseline's synthetic suite."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from md.inference import play_sparse
from md.graphs import generate
from md.model import MultiDismantler

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / "MultiDismantler"
sys.path.insert(0, str(BASE.parent))
from MultiDismantler.md import datasets as original
from MultiDismantler.md.sparse import as_pairs, evaluate_sparse

FAMILIES = ("er", "ba")
COSTS = ("unit", "degree")
SIZES = (32, 64, 128, 256, 512, 1024)
DEGREES = (4, 6, 8)
POLICIES = ("frozen", "native", "m1")
REPLICATES = 20


def seed(kind, n, k):
    return 79100000 + 1000000*FAMILIES.index(kind) + n*10 + k


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **{k: v.cpu().numpy() if torch.is_tensor(v) else v
                                for k,v in arrays.items()})
    tmp.replace(path)


def graph_batch(run, kind, n, k):
    path = run / "graphs" / f"{kind}_{n}_{k}.npz"
    if not path.is_file():
        rng = torch.Generator(device="cuda").manual_seed(seed(kind,n,k))
        a, live, meta = generate(REPLICATES, n, kind=kind, k=k, generator=rng, metadata=True)
        idx = a.triu(1).nonzero(as_tuple=True)
        save(path, indices=torch.stack(idx).int(), weights=a[idx], seed=seed(kind,n,k), **meta)
    else:
        with np.load(path, allow_pickle=False) as z:
            assert z['seed'] == seed(kind,n,k) and z['size'].shape == (REPLICATES, 1)
            ids = torch.as_tensor(z['indices'], device='cuda', dtype=torch.long)
            vals = torch.as_tensor(z['weights'], device='cuda')
        a = torch.zeros((REPLICATES, 2, n, n), device="cuda")
        b, layer, i, j = ids
        a[b, layer, i, j] = vals
        a[b, layer, j, i] = vals
        live = torch.ones((REPLICATES,n), device="cuda", dtype=torch.bool)
    return a, live


def load_net(run, kind, cost):
    folder = (run / kind) if kind != 'baseline' else (BASE / 'runs/main')
    checkpoint = folder / cost / 'best.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    config = state['config']
    assert config['cost'] == cost and config.get('kind','baseline') == kind
    assert config['parameters'] == 7925 and config['dim'] == 32
    net = MultiDismantler()
    net.load_state_dict(state['model'], strict=True)
    return net.cuda().eval(), hashlib.sha256(checkpoint.read_bytes()).hexdigest()


@torch.no_grad()
def native_policy(net, graphs, cost):
    # Original binary preprocessing, action mask and edge coverage. Replay the decisions
    # on the common physical environment to charge only actions and measure empty LMCC=0.
    raw, alive = graphs
    n, b = raw.size(-1), len(raw)
    _, old = evaluate_sparse(net, as_pairs(raw.bool()), n, cost, b=b)
    scores, trace = play_sparse(None,raw,cost,old['actions'])
    assert torch.equal(old['ranks'],trace['ranks'].clamp_min(1))
    torch.testing.assert_close(trace['costs'],old['costs'])
    return scores,trace


def validate(trace, n):
    a, c, r, live = [trace[key] for key in ('actions','costs','ranks','live')]
    active = r[:-1] > 1
    ordered = a.sort(0).values
    checks = torch.stack([(a >= 0).eq(active).all(), (c > 0).eq(active).all(),
                          (a < n).all(), (a >= -1).all(), (r[-1] <= 1).all(),
                          (r[1:] <= r[:-1]).all(), (r >= 0).all(), (live >= r).all(),
                          (live[:-1] - live[1:] >= active.int()).all(),
                          (c.sum(0) <= 1.00001).all(),
                          ((ordered[1:] != ordered[:-1]) | (ordered[:-1] < 0)).all()])
    if not checks.all():
        raise ValueError(f"invalid trace: {checks.tolist()}")


def write_trace(path, digest, result, trace, n=None):
    if n is not None:
        validate(trace,n)
    save(path, checkpoint=digest, scores=result, **trace)
    print(path.name, result.mean(0).tolist(), flush=True)


def communication(args):
    run = args.run
    for kind in args.kinds:
        for n in args.sizes:
            for k in DEGREES:
                graphs = graph_batch(run,kind,n,k)
                for cost in args.costs:
                    for policy in args.policies:
                        path = run / 'communication' / f'{kind}_{n}_{k}_{cost}_{policy}.npz'
                        net, digest = load_net(run,kind if policy=='m1' else 'baseline',cost)
                        if args.resume and path.is_file():
                            with np.load(path) as data:
                                assert data['checkpoint'] == digest
                            continue
                        if policy == 'native':
                            result, trace = native_policy(net,graphs,cost)
                        else:
                            result, trace = play_sparse(net,graphs[0],cost)
                        write_trace(path,digest,result,trace,n)
                del graphs


def transfer(args):
    # Original binary data, MCC edge refinement and sparse inference, no M1 dynamics.
    for cost in args.costs:
        for name in ("baseline", *args.kinds):
            net,digest = load_net(args.run,name,cost)
            for n in args.sizes:
                for family in original.FAMILIES:
                    stem = f"{family}_{n}_{cost}"
                    path = args.run / 'transfer' / f'{stem}_{name}.npz'
                    if args.resume and path.is_file():
                        with np.load(path) as data:
                            assert data['checkpoint'] == digest
                        continue
                    a, _ = original.synthetic(family,n)
                    scores,trace = evaluate_sparse(net,as_pairs(a),n,cost,b=len(a))
                    if name == "baseline":
                        old = BASE / f'runs/main/evaluation_{cost}/{stem}_compact.npz'
                        with np.load(old) as z:
                            np.testing.assert_allclose(z['scores'], scores.cpu(), atol=1e-6)
                    write_trace(path,digest,scores,trace)

            if tuple(args.sizes) == SIZES:
                for dataset in original.REAL:
                    pairs,n = original.real(dataset)
                    stem = f"{dataset}_{n}_{cost}"
                    path = args.run / 'real' / f'{stem}_{name}.npz'
                    if args.resume and path.is_file():
                        with np.load(path) as data:
                            assert data['checkpoint'] == digest
                        continue
                    scores,trace = evaluate_sparse(net,pairs,n,cost)
                    if name == "baseline":
                        old = BASE / f'runs/main/evaluation_{cost}/{stem}_compact.npz'
                        with np.load(old) as z:
                            np.testing.assert_allclose(z['scores'], scores.cpu(), atol=1e-6)
                    write_trace(path,digest,scores,trace)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/main'))
    p.add_argument('--suite',choices=['communication','transfer','both'],default='both')
    p.add_argument('--kinds',nargs='*', choices=FAMILIES, default=FAMILIES)
    p.add_argument('--costs',nargs='+', choices=COSTS, default=COSTS)
    p.add_argument('--sizes',nargs='+',type=int,choices=SIZES,default=SIZES)
    p.add_argument('--policies',nargs='+',choices=POLICIES,default=POLICIES)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.suite != 'transfer':
        communication(args)
    if args.suite != 'communication':
        transfer(args)
    print(f"Elapsed {time.perf_counter()-start:.1f} s")
