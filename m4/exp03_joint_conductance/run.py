"""Short controlled runs on the archived synthetic duplex graphs."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / 'm1_m4' / 'exp01_factorial'))
from core import (BASE, CFG, HERE, Env, Learner, MultiDismantler, Replay,
                  multistep, np, read, sha, torch)
from electric import conductance

GROUPS = {'binary_S': 1., 'binary_J': .5, 'electric_J': .5,
          'electric_S': 1., 'binary_F': 0., 'electric_F': 0.,
          'electric_S75': .75, 'electric_S25': .25}
METRICS = ['structure', 'rcf', 'joint', 'audc']
DIM, BATCH_ENVS, STEPS, SEED = 16, 500, 5000, 2026


class Signals:
    """Only graph-wide reference scales. No division by individual pair values."""
    def __init__(self, env, w):
        self.w = w.double()
        self.n0 = env.alive.sum(1).double()
        c = conductance(env.edges, self.w)
        self.mean = c.sum((2, 3)) / (c > 0).sum((2, 3)).clamp_min(1)
        self.peak = c.sum(-1).amax(-1, keepdim=True)
        self.start = self.total(c)
        assert (self.start > 0).all() and (self.peak > 0).all()
        self.f = torch.ones_like(self.start)
        self.features = self.rows(c)

    def total(self, c):
        x, y = (c / self.mean[:, :, None, None]).unbind(1)
        # Sum both orientations of the harmonic mean, then divide by two.
        return (x*y / (x+y).clamp_min(1e-30)).sum((1, 2))

    def rows(self, c):
        return (c.sum(-1) / self.peak).float()

    def info(self, env, electric):
        base = env.info()
        return torch.cat([base, self.features.flatten(1)], 1) if electric else base

    def step(self, env, action):
        active = self.f > 0
        structural = env.rank > 1
        env.advance(action, active)
        c = conductance(env.edges, self.w)
        self.f = self.total(c) / self.start
        self.features = self.rows(c)
        s = structural * env.rank.double() / env.initial
        return s, self.f


class ElectricNet(MultiDismantler):
    """Reuse the model's node input slot. The graph and mask stay binary."""
    def forward(self, edges, info, weight=None, reconstruct=False):
        degree = edges.float().sum(-1)
        degree = degree / degree.amax(-1, keepdim=True).clamp_min(1)
        rows = info[:, 4:].reshape_as(degree)
        return super().forward(edges, info[:, :4], .75*degree + .25*rows, reconstruct)


class StateReplay(Replay):
    def __init__(self, electric, capacity=CFG['capacity'], n=50):
        super().__init__(capacity, 'unit', n=n)
        if electric:
            for key in ('info', 'next_info'):
                self.data[key] = torch.empty(capacity, 4+2*n, device=self.device)


def reward(s, f, n0, alpha):
    return (-(alpha*s + (1-alpha)*f) / n0).float()


@torch.no_grad()
def collect(net, data, alpha, eps, replay):
    a, v, w = data
    env = Env(a, v, True)
    sig = Signals(env, w)
    electric = isinstance(net, ElectricNet)
    states, infos, acts, rewards, valid = [], [], [], [], []
    for t in range(a.size(-1)):
        active = sig.f > 0
        if t % 8 == 0 and not active.any().item():
            break
        states.append(env.edges)
        infos.append(sig.info(env, electric))
        valid.append(active)
        random = torch.rand(v.shape, device=a.device).masked_fill(~env.edges[:, 0].any(-1), -torch.inf).argmax(1)
        if eps < 1:
            greedy = net(env.edges, infos[-1]).argmax(1)
            action = torch.where(torch.rand(len(a), device=a.device) < eps, random, greedy)
        else:
            action = random
        acts.append(action)
        s, f = sig.step(env, action)
        rewards.append(reward(s, f, sig.n0, alpha))
    states = torch.stack(states + [env.edges])
    infos = torch.stack(infos + [sig.info(env, electric)])
    valid = torch.stack(valid + [sig.f > 0])
    t, i = valid[:-1].nonzero(as_tuple=True)
    nxt = (t+5).clamp_max_(len(acts))
    return replay.add(dict(edges=states[t, i], info=infos[t, i], action=torch.stack(acts)[t, i],
                           reward=multistep(torch.stack(rewards))[t, i], future=states[nxt, i],
                           next_info=infos[nxt, i], done=~valid[nxt, i]))


@torch.no_grad()
def evaluate(net, data):
    a, v, w = data
    env = Env(a, v, True)
    sig = Signals(env, w)
    out = torch.zeros(len(a), 4, dtype=torch.float64, device=a.device)
    valid = torch.ones(len(a), dtype=torch.bool, device=a.device)
    for t in range(a.size(-1)):
        active = sig.f > 0
        if t % 8 == 0 and not active.any().item():
            break
        prev = sig.f
        q = net(env.edges, sig.info(env, isinstance(net, ElectricNet)))
        action = q.argmax(1)
        valid &= ~active | torch.isfinite(q.amax(1))
        s, f = sig.step(env, action)
        valid &= (f >= 0) & (f <= prev + 1e-8) & ((f > 0) | (env.rank <= 1))
        out[:, 0] += s / sig.n0
        out[:, 1] += f / sig.n0
        out[:, 3] += s / env.size
    out[:, 2] = out[:, :2].mean(1)
    assert (valid & (sig.f == 0) & (env.rank <= 1)).all() and torch.isfinite(out).all()
    return out.cpu().numpy()


def experiment(group, folder):
    start = time.monotonic()
    alpha = GROUPS[group]
    electric = group.startswith('electric')
    torch.backends.cuda.matmul.allow_tf32 = True
    train, val = read('train_uv'), read('val_uv')
    torch.manual_seed(SEED)
    net = (ElectricNet if electric else MultiDismantler)(DIM).cuda()
    cfg = dict(group=group, alpha=alpha, electric=electric, row_mix=.25 if electric else 0.,
               parameters=sum(p.numel() for p in net.parameters()), seed=SEED, steps=STEPS,
               selection='min validation joint', batch=CFG['batch'], lr=CFG['lr'], envs=BATCH_ENVS,
               dim=DIM, capacity=CFG['capacity'], epsilon_decay=2000, validate_every=500,
               gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               initial_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest(),
               hashes={p.name:sha(p) for p in [Path(__file__), HERE/'core.py', HERE/'electric.py',
                       BASE/'md/model.py', BASE/'md/learner.py', HERE/'data/train_uv.jsonl', HERE/'data/val_uv.jsonl']})
    (folder/'config.json').write_text(json.dumps(cfg, indent=2))
    replay = StateReplay(electric)
    learner = Learner(net, replay, cfg['batch'], cfg['lr'], True)
    episodes = 0
    def gather(eps):
        nonlocal episodes
        i = episodes % len(train[0])
        collect(net, tuple(x[i:i+BATCH_ENVS] for x in train), alpha, eps, replay)
        episodes += BATCH_ENVS
    while episodes < 1024:
        gather(1.)
    history = []
    for u in range(STEPS):
        if u and u % 125 == 0:
            gather(1-.95*min(1., u/2000))
        if u and u % 1000 == 0:
            learner.target.load_state_dict(net.state_dict())
        learner.step()
        if (u+1) % 500 == 0:
            scores = evaluate(net, val).mean(0)
            assert torch.isfinite(learner.stats).all()
            row = dict(step=u+1, seconds=round(time.monotonic()-start, 3), **dict(zip(METRICS, scores)))
            print(group, row, flush=True)
            history.append(row)
            torch.save(net.state_dict(), folder/f'{u+1}.pt')
            (folder/'val.json').write_text(json.dumps(history, indent=2))
    selection = dict(best=min(history, key=lambda x:x['joint'])['step'], last=STEPS)
    (folder/'selection.json').write_text(json.dumps(selection, indent=2))
    del learner, replay, train, val
    torch.backends.cuda.matmul.allow_tf32 = False
    net.eval()
    for step in sorted(set(selection.values())):
        net.load_state_dict(torch.load(folder/f'{step}.pt', map_location='cpu', weights_only=True))
        rows = []
        for family in ['er', 'ba']:
            for n in [30, 40, 50, 100, 200]:
                key = f'test_{n}_{family}'
                values = evaluate(net, read(key))
                rows.extend([[f'{key}_{j}', family, n, *r] for j, r in enumerate(values)])
        assert len(rows) == 1600
        with (folder/f'test_{step}.csv').open('w') as file:
            writer = csv.writer(file)
            writer.writerow(['id', 'family', 'N', *METRICS])
            writer.writerows(rows)
        print('test', group, step, np.array([r[3:] for r in rows]).mean(0), flush=True)
    (folder/'seconds').write_text(str(time.monotonic()-start))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=GROUPS)
    p.add_argument('--out', type=Path, default=ROOT)
    args = p.parse_args()
    folder = args.out / args.group
    folder.mkdir(parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        experiment(args.group, folder)
