"""Original PPO and the existing weighted communication simulator."""
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASK = ROOT/'m1_m3_m4/exp02_total_conductance_ppo'
POOL = ROOT/'m1_m4/exp01_factorial'
sys.path[:0] = [str(ROOT),str(ROOT/'m3/exp01_ppo'),str(POOL),str(TASK)]
from ppo import ActorCritic, PPO, gae
from core import read, sha
from functional import Communication, evaluate, peel
from m2.exp06_node_attention.attention import NodeAttention, GROUPS, FIRST, FOLLOW, WIDE, EARLY

SEEDS = (2026,2027,2028)


class Policy(ActorCritic):
    def __init__(self, group, dim=32):
        super().__init__(dim)
        # Do not let additional parameters advance the PPO sampling stream.
        with torch.random.fork_rng(devices=[]):
            actor = NodeAttention(group, dim)
        actor.load_state_dict({**actor.state_dict(), **self.actor.state_dict()})
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


def load_actor(root, group, seed, tag='best', device='cuda'):
    ck = torch.load(root/group/str(seed)/(tag+'.pt'),map_location='cpu',weights_only=True)
    cfg = ck['config']
    assert (cfg['group'],cfg['seed'],cfg['privileged']) == (group,seed,None)
    actor = NodeAttention(group)
    actor.load_state_dict(ck['model'])
    return actor.to(device).eval(), ck['metrics']['update']
