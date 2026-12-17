"""Paired standard PPO training with fixed graph pools and pure total conductance."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from partner_policy import SEEDS, GROUPS, PartnerEnv, PartnerPolicy, PPO, gae, read, evaluate, check_sources, K


def digest(module):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in module.parameters())).hexdigest()


@torch.no_grad()
def rollout(net, graphs, a, diagnostic=False, offset=0):
    env = PartnerEnv(graphs, a.group, 1000000*a.seed+offset)
    rows = []
    for t in range(env.edges.size(-1)):
        active = env.f > 0
        if t % 8 == 0 and not active.any():
            break
        edges, info, paths = env.edges, env.info(), env.observation()
        logits, value, _ = net(edges, info, paths)
        logits = logits.masked_fill(~active[:, None], 0)
        action = torch.multinomial(logits.softmax(1), 1)
        logp = logits.log_softmax(1).gather(1, action).flatten()
        reward = env.step(action[:, 0]).float()
        rows.append((edges, info, paths, action[:, 0], logp, value, reward, active))
    edges, info, paths, action, logp, val, r, valid = map(torch.stack, zip(*rows))
    if not (env.f == 0).all() or not torch.isfinite(r).all():
        raise RuntimeError('Incomplete rollout')
    adv, ret = gae(r, val, valid, a.gamma, a.lam)
    t, i = valid.nonzero(as_tuple=True)
    data = dict(weight=paths[t,i], edges=edges[t,i], info=info[t,i], action=action[t,i],
                old_logp=logp[t,i], advantage=adv[t,i], returns=ret[t,i])
    if diagnostic:
        return data, (r, valid, val, action, info)
    return data


def train(a, graphs, val):
    start = time.monotonic()
    folder = Path(a.out) / a.group / str(a.seed)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()
    net = PartnerPolicy(a.group, a.dim).cuda()
    learner = PPO(net, a)
    cfg = dict(vars(a), sample_limit=K, evaluation_seed=17041, objective='total_conductance', reward='-F_after/N0', cost='unit',
               normalization='initial stable count', privileged=None, algorithm='standard PPO',
               selection='min validation rcf', parameters=sum(p.numel() for p in net.actor.parameters()),
               critic_parameters=sum(p.numel() for p in net.critic.parameters()),
               initial_actor=digest(net.actor), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    (folder / 'config.json').write_text(json.dumps(cfg, indent=2))
    best, last, episodes, transitions = math.inf, 0, 0, 0
    with (folder / 'train.jsonl').open('x') as log:
        while learner.updates < a.updates:
            j = episodes % len(graphs[0])
            data = rollout(net, tuple(x[j:j+a.envs] for x in graphs), a, offset=episodes)
            n = len(data['action'])
            if n < a.batch:
                raise ValueError('Too few active transitions')
            episodes += a.envs
            transitions += n
            for _ in range(a.epochs):
                order = torch.randperm(n, device='cuda')[:n//a.batch*a.batch]
                for indices in order.view(-1, a.batch).unbind():
                    learner.step(data, indices)
                    u = learner.updates
                    if u != 250 and u % 500 and u != a.updates:
                        continue
                    score = float(evaluate(net.actor, val, a.group).mean())
                    stats = (learner.stats/(u-last)).tolist()
                    if not all(math.isfinite(x) for x in [score, *stats]):
                        raise FloatingPointError((score, stats))
                    learner.stats.zero_()
                    last = u
                    row = dict(update=u, episodes=episodes, transitions=transitions,
                               seconds=round(time.monotonic()-start, 3), rcf=score,
                               peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                               **dict(zip(learner.fields, stats)))
                    print(a.group, a.seed, json.dumps(row), flush=True)
                    print(json.dumps(row), file=log, flush=True)
                    ck = dict(config=cfg, metrics=row, model=net.actor.state_dict(), critic=net.critic.state_dict())
                    if score < best:
                        best = score
                        torch.save(ck, folder/'best.pt')
                    if u == a.updates:
                        torch.save(ck, folder/'last.pt')
                        return
            del data


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='runs/main')
    p.add_argument('--groups', choices=GROUPS, nargs='+', default=list(GROUPS))
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--updates', type=int, default=2500)
    p.add_argument('--eager', action='store_true')
    args = p.parse_args()
    if args.updates < 1:
        p.error('Positive update budget required')
    check_sources()
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        train_set, val_set = read('train_uv'), read('val_uv')
        for group in args.groups:
            for seed in args.seeds:
                a = argparse.Namespace(out=args.out, group=group, seed=seed, updates=args.updates,
                                       eager=args.eager, dim=32, batch=768, envs=500, validation=512,
                                       epochs=4, gamma=1., lam=.95, lr=.0003, vf=.5, clip=.2,
                                       entropy=.01, max_grad_norm=.5)
                train(a, train_set, val_set)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
