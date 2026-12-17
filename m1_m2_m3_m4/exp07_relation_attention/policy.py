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
from functional import Communication, evaluate as base_evaluate, peel
from m2.exp07_relation_attention.relation import RelationActor, GROUPS, FIRST, SHUFFLE, STRUCT, TWO, permutation, pack
PREV = HERE.parent/"exp06_node_attention"
SETS = [(f,n) for f in ("er","ba") for n in (30,40,50,100,200)]

def read_dev(f,n,device="cuda"):
    return torch.load(PREV/"runs"/"dev"/f"{f}_{n}.pt",map_location=device,weights_only=True)

SEEDS = (2026,2027,2028)


class Policy(ActorCritic):
    def __init__(self, group, dim=32):
        super().__init__(dim)
        # Do not let additional parameters advance the PPO sampling stream.
        with torch.random.fork_rng(devices=[]):
            actor = RelationActor(group, dim)
        actor.load_state_dict({**actor.state_dict(), **self.actor.state_dict()})
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


def load_actor(root, group, seed, tag='best', device='cuda'):
    ck = torch.load(root/group/str(seed)/(tag+'.pt'),map_location='cpu',weights_only=True)
    cfg = ck['config']
    assert (cfg['group'],cfg['seed'],cfg['privileged']) == (group,seed,None)
    actor = RelationActor(group)
    actor.load_state_dict(ck['model'])
    return actor.to(device).eval(), ck['metrics']['update']


def inputs(actor, edges, rng):
    return pack(edges,permutation(edges,actor.mode,rng)) if actor.mode and not actor.disabled else None


class Predict:
    def __init__(self,actor,seed=73001,device='cuda'):
        self.actor=actor
        self.rng=torch.Generator(device=device).manual_seed(seed)

    def __call__(self,edges,info):
        return self.actor(edges,info,inputs(self.actor,edges,self.rng))


def evaluate(actor,graphs,seed=73001):
    return base_evaluate(Predict(actor,seed,graphs[0].device),graphs)
