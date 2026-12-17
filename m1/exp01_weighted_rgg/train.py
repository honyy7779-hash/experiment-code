"""Train compact MultiDismantler agents within a shared wall-clock budget."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from md.env import evaluate
from md.graphs import generate
from md.learner import Learner, Replay, collect
from md.model import MultiDismantler


def run(args, cost, start, deadline):
    torch.manual_seed(args.seed)
    folder = Path(args.out) / cost
    folder.mkdir(parents=True, exist_ok=False)
    net = MultiDismantler(args.dim).cuda()
    replay = Replay(args.capacity, cost)
    learner = Learner(net, replay, args.batch, args.lr, not args.eager)
    offset = 0 if args.kind == "er" else 1000000
    train_rng = torch.Generator(device="cuda").manual_seed(args.seed + offset)
    val = generate(args.validation, 50, low=30, kind=args.kind, k=None if cost == "unit" else 6.,
                   generator=torch.Generator(device="cuda").manual_seed(882103 + offset))
    config = dict(vars(args), cost=cost, graph_seed=args.seed+offset, validation_seed=882103+offset, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  parameters=sum(p.numel() for p in net.parameters()))
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    best = math.inf
    seen, episodes, last = 0, 0, 0
    while episodes < 1024:
        seen += collect(net, replay, args.envs, 1., cost, args.kind, train_rng)
        episodes += args.envs
    log = (folder / "train.jsonl").open("w")
    stop = False
    while learner.updates < args.updates:
        u = learner.updates
        eps = 1 - .95*min(1., u/10000.)
        if u and u % args.collect_every == 0:
            seen += collect(net, replay, args.envs, eps, cost, args.kind, train_rng)
            episodes += args.envs
        if u and u % args.target_every == 0:
            learner.target.load_state_dict(net.state_dict())
        learner.step()
        u += 1
        if u % 250 == 0 or u == args.updates:
            torch.cuda.synchronize()
            stop = time.perf_counter() >= deadline or u == args.updates
            if u % args.validate_every == 0 or stop or u == 250:
                result = evaluate(net, val, cost).mean(0)
                mse, recon, audc, cs = torch.cat((learner.stats/(u-last), result)).tolist()
                if not all(math.isfinite(x) for x in (mse, recon, audc, cs)):
                    raise FloatingPointError("non-finite training or validation result")
                learner.stats.zero_()
                last = u
                metrics = dict(update=u, seconds=round(time.perf_counter()-start, 3),
                               episodes=episodes, transitions=seen, epsilon=eps, mse=mse,
                               recon=recon, val_audc=audc, val_cstar=cs,
                               peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
                line = json.dumps(metrics)
                print(cost, line, flush=True)
                print(line, file=log, flush=True)
                if audc < best or stop:
                    checkpoint = dict(config=config, metrics=metrics, model=net.state_dict())
                    if audc < best:
                        best = audc
                        torch.save(checkpoint, folder / "best.pt")
                    if stop:
                        torch.save(checkpoint, folder / "last.pt")
        if stop:
            break
    log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=["er", "ba"])
    parser.add_argument("--cost", choices=["unit", "degree", "both"], default="both")
    parser.add_argument("--out", default=time.strftime("runs/%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--batch", type=int, default=768)
    parser.add_argument("--envs", type=int, default=500)
    parser.add_argument("--collect-every", type=int, default=125)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--target-every", type=int, default=1000)
    parser.add_argument("--validate-every", type=int, default=2500)
    parser.add_argument("--validation", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.e-4)
    parser.add_argument("--updates", type=int, default=100000)
    parser.add_argument("--minutes", type=float, default=120.)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(args.minutes, args.batch, args.updates, args.envs, args.capacity, args.validation,
           args.target_every, args.collect_every, args.lr) <= 0 or args.dim < 2:
        parser.error("training settings must be positive and dim >= 2")
    if args.validate_every <= 0 or args.validate_every % 250:
        parser.error("--validate-every must be a positive multiple of 250")
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    costs = ["unit", "degree"] if args.cost == "both" else [args.cost]
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, cost in enumerate(costs):
            torch.cuda.reset_peak_memory_stats()
            now = time.perf_counter()
            deadline = now + (start + 60*args.minutes - now)/(len(costs)-i)
            run(args, cost, start, deadline)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
