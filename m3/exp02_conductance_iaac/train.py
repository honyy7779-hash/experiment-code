"""Train PPO with the same validation and greedy checkpoint selection as train.py."""
import argparse
import json
import math
from pathlib import Path
import time
import torch

from asymmetric import ActorCritic, PPO, rollout
from md.env import evaluate
from md.graphs import generate


def train(a):
    start = time.perf_counter()
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.cost
    out.mkdir(parents=True, exist_ok=False)
    net = ActorCritic(a.dim).cuda()
    learner = PPO(net, a)
    val = generate(a.validation, 50, low=30, k=None if a.cost == "unit" else 6.,
                   generator=torch.Generator(device="cuda").manual_seed(882103))
    config = dict(vars(a), privileged="F", torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  parameters=sum(p.numel() for p in net.actor.parameters()),
                  critic_parameters=sum(p.numel() for p in net.critic.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    best = math.inf
    episodes = seen = last = 0
    with (out / "train.jsonl").open("w") as log:
        while learner.updates < a.updates:
            data = rollout(net, a)
            n = len(data["action"])
            if n < a.batch:
                raise ValueError("rollout too small, increase --envs or reduce --batch")
            episodes += a.envs
            seen += n
            for epoch in range(a.epochs):
                # Drop a different random remainder each epoch for fixed CUDA shapes.
                order = torch.randperm(n, device="cuda")[:n // a.batch * a.batch]
                for indices in order.view(-1, a.batch).unbind():
                    learner.step(data, indices)
                    u = learner.updates
                    if u == 250 or u % a.validate_every == 0 or u == a.updates:
                        score = evaluate(net.actor, val, a.cost).mean(0)
                        vals = torch.cat((learner.stats / (u-last), score)).tolist()
                        if not all(map(math.isfinite, vals)):
                            raise FloatingPointError(vals)
                        learner.stats.zero_()
                        last = u
                        metrics = dict(update=u, seconds=round(time.perf_counter()-start, 3),
                                       episodes=episodes, transitions=seen, val_audc=vals[-2],
                                       val_cstar=vals[-1], peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                                       **dict(zip(learner.fields, vals)))
                        line = json.dumps(metrics)
                        print(a.cost, line, flush=True)
                        print(line, file=log, flush=True)
                        state = dict(config=config, metrics=metrics, model=net.actor.state_dict(),
                                     critic=net.critic.state_dict())
                        if vals[-2] < best:
                            best = vals[-2]
                            torch.save(state, out / "best.pt")
                        if u == a.updates:
                            torch.save(state, out / "last.pt")
                            return
            # Auxiliary matched-episode comparison, excluded from model selection.
            if episodes == 11000:
                torch.cuda.synchronize()
                record = dict(update=learner.updates, episodes=episodes, transitions=seen,
                              seconds=round(time.perf_counter()-start, 3))
                torch.save(dict(config=config, metrics=record, model=net.actor.state_dict(),
                                critic=net.critic.state_dict()), out / "episodes11000.pt")
            del data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--cost", required=True, choices=["unit", "degree"])
    for name, default in dict(seed=2026, dim=32, batch=768, envs=500, validation=512,
                              validate_every=500, updates=2500, epochs=4).items():
        p.add_argument("--" + name.replace("_", "-"), default=default, type=int)
    for name, default in dict(lr=3.e-4, gamma=1., lam=.95, clip=.2, entropy=.01,
                              vf=.5, max_grad_norm=.5).items():
        p.add_argument("--" + name.replace("_", "-"), default=default, type=float)
    p.add_argument("--eager", action="store_true")
    a = p.parse_args()
    if min(a.batch, a.envs, a.validation, a.validate_every, a.updates, a.epochs,
           a.lr, a.max_grad_norm) <= 0 or a.dim < 2:
        p.error("expected positive training settings and dim >= 2")
    if not (0 <= a.gamma <= 1 and 0 <= a.lam <= 1 and 0 < a.clip < 1):
        p.error("invalid gamma, lam or clip")
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        train(a)


if __name__ == "__main__":
    main()
