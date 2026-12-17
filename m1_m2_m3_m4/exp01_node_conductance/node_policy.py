"""Connect the module 2 node encoder to the unchanged E critic and simulator."""
from pathlib import Path
import sys
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREVIOUS=ROOT/'m1_m3_m4/exp03_critic_def'
sys.path[:0]=[str(PREVIOUS),str(ROOT)]
from features import (CriticSignals, MultiCritic, FIELDS, SEEDS, METRICS,
                      PPO, gae, digest, read, sha)
from m2.exp01_node_conductance.node_actor import NodeActor, node_conductance


class NodePolicy(MultiCritic):
    def __init__(self, dim=32):
        super().__init__(dim,'E')
        # Keep identical shared initialization and the original E critic.
        with torch.random.fork_rng(devices=[]):
            actor = NodeActor(dim)
        base = self.actor.state_dict()
        base['initial.weight'] = torch.nn.functional.pad(base['initial.weight'], (0,1))
        actor.load_state_dict(base)
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


@torch.no_grad()
def evaluate(actor,graphs,disable=False):
    env=CriticSignals(*graphs)
    area=torch.zeros_like(env.f)
    for t in range(env.edges.size(-1)):
        if t%8==0 and not (env.f>0).any():
            break
        signal=node_conductance(env.current)
        if disable:
            signal.zero_()
        logits=actor(env.edges,env.info(),signal)
        area-=env.step(logits.argmax(1))
    if not ((env.f==0)&torch.isfinite(area)).all():
        raise RuntimeError('invalid rollout')
    return area[:,None].cpu().numpy()
