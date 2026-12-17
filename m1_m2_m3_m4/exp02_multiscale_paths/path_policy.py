"""Standard PPO on public graph observations, with the original pure RCF reward."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = ROOT / "m1_m3_m4/exp02_total_conductance_ppo"
OLD = PREV / "runs/main"
sys.path[:0] = [str(ROOT), str(ROOT/"m3/exp01_ppo"), str(ROOT/"m1_m4/exp01_factorial"), str(PREV)]
from ppo import ActorCritic, PPO, gae
from core import read, sha
from functional import Communication
from m2.exp02_multiscale_paths.path_actor import PathActor, Wedges, direct_weights, encode

SEEDS = (2026, 2027, 2028)
GROUPS = ("full", "local", "direct")


class PathPolicy(ActorCritic):
    def __init__(self, dim=32):
        super().__init__(dim)
        # Keep every original parameter and the random stream of standard PPO.
        with torch.random.fork_rng(devices=[]):
            actor = PathActor(dim)
        actor.load_state_dict(dict(self.actor.state_dict(), path_mix=actor.path_mix))
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


class PathEnv(Communication):
    def __init__(self, graphs, mode="full"):
        super().__init__(*graphs)
        self.mode = mode
        self.wedges = Wedges(direct_weights(self.edges, self.weights)) if mode != "direct" else None

    def fused_total(self, c):
        self.current = c
        return super().fused_total(c)

    def observation(self):
        w = direct_weights(self.edges, self.weights)
        return encode(w, self.current, self.wedges, self.mode)


@torch.no_grad()
def evaluate(actor, graphs, mode="full"):
    env = PathEnv(graphs, mode)
    area = torch.zeros_like(env.f)
    for t in range(env.edges.size(-1)):
        if t % 8 == 0 and not (env.f > 0).any():
            break
        logits = actor(env.edges, env.info(), env.observation())
        area -= env.step(logits.argmax(1))
    if not ((env.f == 0) & torch.isfinite(area)).all():
        raise RuntimeError("Incomplete or nonfinite evaluation")
    return area.cpu().numpy()
