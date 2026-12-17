"""Curve reconstruction using the current E signals."""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from curve_policy import (K, CurvePolicy, CurvePPO, GROUPS, FIELDS, SEEDS,
                          METRICS, digest, evaluate, read, rollout)


def train(a, graphs, val):
    start = time.monotonic()
    folder = Path(a.out) / a.group / str(a.seed)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()
    net = CurvePolicy(a.dim, a.group).cuda()
    learner = CurvePPO(net, a)
    cfg = dict(vars(a), objective='total_conductance', reward='-F_after/N0', cost='unit', normalization='initial stable count',
               privileged=list(FIELDS['E']), horizon=K,
               selection='min validation rcf', parameters=sum(p.numel() for p in net.actor.parameters()),
               critic_parameters=sum(p.numel() for p in net.critic.parameters()),
               initial_actor=digest(net.actor), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    (folder / 'config.json').write_text(json.dumps(cfg, indent=2))
    best, last, episodes, transitions = math.inf, 0, 0, 0
    with (folder / 'train.jsonl').open('x') as log:
        while learner.updates < a.updates:
            j = episodes % len(graphs[0])
            data = rollout(net, tuple(x[j:j+a.envs] for x in graphs), a)
            n = len(data['action'])
            if n < a.batch:
                raise ValueError('too few active transitions')
            episodes += a.envs
            transitions += n
            for _ in range(a.epochs):
                order = torch.randperm(n, device='cuda')[:n//a.batch*a.batch]
                for indices in order.view(-1, a.batch).unbind():
                    learner.step(data, indices)
                    u = learner.updates
                    if u != 250 and u % 500 and u != a.updates:
                        continue
                    scores = evaluate(net.actor, val).mean(0)
                    stats = (learner.stats/(u-last)).tolist()
                    if not all(math.isfinite(x) for x in [*scores, *stats]):
                        raise FloatingPointError((scores, stats))
                    learner.stats.zero_()
                    last = u
                    row = dict(update=u, episodes=episodes, transitions=transitions,
                               seconds=round(time.monotonic()-start, 3),
                               peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                               **dict(zip(learner.fields,stats)), **dict(zip(METRICS,map(float,scores))))
                    print(a.group, a.seed, json.dumps(row), flush=True)
                    print(json.dumps(row), file=log, flush=True)
                    ck = dict(config=cfg, metrics=row, model=net.actor.state_dict(), critic=net.critic.state_dict())
                    if row['rcf'] < best:
                        best = row['rcf']
                        torch.save(ck, folder/'best.pt')
                    if u == a.updates:
                        torch.save(ck, folder/'last.pt')
                        return
            del data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='runs/main')
    parser.add_argument('--groups', choices=GROUPS, nargs='+', default=list(GROUPS))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--updates', type=int, default=2500)
    parser.add_argument('--eager', action='store_true')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('positive update budget required')
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        train_set, val_set = read('train_uv'), read('val_uv')
        for seed in args.seeds:
            for group in args.groups:
                a = argparse.Namespace(out=args.out, group=group, seed=seed, updates=args.updates,
                                       eager=args.eager, dim=32, batch=768, envs=500, validation=512,
                                       epochs=4, gamma=1., lam=.95, lr=.0003, vf=.5, clip=.2,
                                       entropy=.01, max_grad_norm=.5, curve_coef=.1)
                train(a, train_set, val_set)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
