"""Reuse the public-state actor-critic, pure reward, data and standard PPO."""
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'exp03_path_controls'))
from control_policy import (ARCHIVE, ROOT, SEEDS, ActorCritic, PPO, gae, read, sha,
                            check_sources)
from path_policy import PathEnv
from m2.exp04_partner_matching.matching import Inputs, MatchingActor, GROUPS, PAIR, K


class PartnerPolicy(ActorCritic):
    def __init__(self, group, dim=32):
        super().__init__(dim)
        with torch.random.fork_rng(devices=[]):
            actor = MatchingActor(group, dim)
        actor.load_state_dict({**actor.state_dict(), **self.actor.state_dict()})
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


class PartnerEnv(PathEnv):
    def __init__(self, graphs, group, seed=17041):
        super().__init__(graphs, 'direct')
        self.inputs = Inputs(self.edges, self.weights, group, seed)

    def observation(self):
        strength = None
        if self.inputs.group in PAIR:
            strength = self.current / self.scale[:, :, None, None]
        return self.inputs(self.edges, strength)


@torch.no_grad()
def evaluate(actor, graphs, group, seed=17041):
    env = PartnerEnv(graphs, group, seed)
    area = torch.zeros_like(env.f)
    for t in range(env.edges.size(-1)):
        if t % 8 == 0 and not (env.f > 0).any():
            break
        logits = actor(env.edges, env.info(), env.observation())
        area -= env.step(logits.argmax(1))
    if not ((env.f == 0) & torch.isfinite(area)).all():
        raise RuntimeError('Incomplete or nonfinite evaluation')
    return area.cpu().numpy()
