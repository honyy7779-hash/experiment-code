"""M1 communication graph, M3 PPO, M4 aggregate conductance and joint reward."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M3 = ROOT / 'm3/exp02_conductance_iaac'
M4 = ROOT / 'm4/exp03_joint_conductance'
sys.path[:0] = [str(M3), str(M4)]
from asymmetric import ActorCritic, Standard, PPO, gae
from run import Signals, Env, read, reward, evaluate, METRICS, sha

GROUPS = ('asymmetric', 'standard')
SEEDS = (2026, 2027, 2028)


@torch.no_grad()
def rollout(net, graphs, a, diagnostic=False):
    adj, alive, weights = graphs
    env = Env(adj, alive, True)
    sig = Signals(env, weights)
    privileged = a.group == 'asymmetric'
    rows = []
    # Only the critic sees pre-action F. Both rewards use post-cascade F.
    for t in range(adj.size(-1)):
        active = sig.f > 0
        if t % 8 == 0 and not active.any().item():
            break
        edges, info = env.edges, env.info()
        before = sig.f
        if privileged:
            info = torch.cat((info, before.float()[:, None]), 1)
        logits, value, _ = net(edges, info, None)
        logits = logits.masked_fill(~active[:, None], 0)
        action = torch.multinomial(logits.softmax(1), 1)
        logp = logits.log_softmax(1).gather(1, action).flatten()
        structure, after = sig.step(env, action[:, 0])
        r = reward(structure, after, sig.n0, .5)
        rows.append((edges, info, action[:, 0], logp, value, r, active))
    edges, info, action, logp, val, r, valid = map(torch.stack, zip(*rows))
    if not ((sig.f == 0) & (env.rank <= 1)).all():
        raise RuntimeError('incomplete rollout')
    adv, ret = gae(r, val, valid, a.gamma, a.lam)
    t, i = valid.nonzero(as_tuple=True)
    data = dict(edges=edges[t,i], info=info[t,i], action=action[t,i], old_logp=logp[t,i],
                advantage=adv[t,i], returns=ret[t,i])
    if diagnostic:
        return data, (r, valid, val, action, info)
    return data


def digest(module):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in module.parameters())).hexdigest()


def train(a, graphs, val):
    start = time.monotonic()
    folder = Path(a.out) / a.group / str(a.seed)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()
    net = (ActorCritic if a.group == 'asymmetric' else Standard)(a.dim).cuda()
    learner = PPO(net, a)
    cfg = dict(vars(a), alpha=.5, cost='unit', normalization='initial stable count',
               privileged='F_t' if a.group == 'asymmetric' else None,
               selection='min validation joint', parameters=sum(p.numel() for p in net.actor.parameters()),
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
                    if row['joint'] < best:
                        best = row['joint']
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
                                       entropy=.01, max_grad_norm=.5)
                train(a, train_set, val_set)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
