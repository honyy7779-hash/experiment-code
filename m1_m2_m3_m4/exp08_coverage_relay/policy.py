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
from m2.exp08_coverage_relay.coverage_actor import make_actor, GROUPS, FIRST, LOCAL, RELAY, LocalInputs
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
            actor = make_actor(group, dim)
        actor.load_state_dict({**actor.state_dict(), **self.actor.state_dict()})
        self.code = group
        actor.code = group
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


def load_actor(root, group, seed, tag='best', device='cuda'):
    ck = torch.load(root/group/str(seed)/(tag+'.pt'),map_location='cpu',weights_only=True)
    cfg = ck['config']
    assert (cfg['group'],cfg['seed'],cfg['privileged']) == (group,seed,None)
    actor = make_actor(group)
    actor.load_state_dict(ck['model'])
    actor.code = group
    return actor.to(device).eval(), ck['metrics']['update']



def features(code,edges,control):
    return LocalInputs(code,edges,control) if code in LOCAL else None


def evaluate(actor,graphs):
    cache=features(actor.code,graphs[0],graphs[2])
    if cache is None:
        return base_evaluate(actor,graphs)
    return base_evaluate(lambda e,x: actor(e,x,cache(e)),graphs)
