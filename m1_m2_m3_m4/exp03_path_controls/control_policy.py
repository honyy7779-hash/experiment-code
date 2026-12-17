"""Run C, D, G and H using the same standard PPO and pure RCF environment as exp02."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'exp02_multiscale_paths'
ARCHIVE = PREV/'runs/main'
sys.path.insert(0, str(PREV))
from path_policy import ROOT, OLD, SEEDS, PathPolicy, ActorCritic, PPO, gae, Communication, read, sha
from train_paths import digest
from m2.exp03_path_controls.controls import CapacityActor, LocalInputs

GROUPS = ('C', 'D', 'G', 'H')
PRIOR = {'A':'standard', 'B':'direct', 'E':'local', 'F':'full'}
ACTIVE = {'A':7925, 'B':8949, 'C':9973, 'D':8981, 'E':10005, 'F':11061, 'G':10005, 'H':10005}
FEATURES = {'C':'W,T', 'D':'W,q', 'G':'binary topology + residual MLP', 'H':'unit W,T,q'}


def check_sources():
    for folder in (OLD, ARCHIVE):
        manifest = json.loads((folder/'sha256.json').read_text())
        for path, expected in manifest.items():
            if sha(ROOT/path) != expected:
                raise RuntimeError(f'Archive mismatch: {path}')
        print(f'Checked {len(manifest)} files from {folder.parent.parent.name}', flush=True)


class CapacityPolicy(ActorCritic):
    def __init__(self, dim=32):
        super().__init__(dim)
        with torch.random.fork_rng(devices=[]):
            actor = CapacityActor(dim)
        state = actor.state_dict()
        state.update(self.actor.state_dict())
        actor.load_state_dict(state)
        self.actor = actor
        self.actor.layer.register_forward_pre_hook(self._remember_state)


def make_policy(group, dim=32):
    if group not in GROUPS:
        raise ValueError(group)
    return CapacityPolicy(dim) if group == 'G' else PathPolicy(dim)


class ControlEnv(Communication):
    def __init__(self, graphs, group):
        super().__init__(*graphs)
        self.inputs = None if group == 'G' else LocalInputs(self.edges, self.weights, group)

    def observation(self):
        return None if self.inputs is None else self.inputs(self.edges)


@torch.no_grad()
def evaluate(actor, graphs, group):
    env = ControlEnv(graphs, group)
    area = torch.zeros_like(env.f)
    for t in range(env.edges.size(-1)):
        if t % 8 == 0 and not (env.f > 0).any():
            break
        logits = actor(env.edges, env.info(), env.observation())
        area -= env.step(logits.argmax(1))
    if not ((env.f == 0) & torch.isfinite(area)).all():
        raise RuntimeError("Incomplete or nonfinite evaluation")
    return area.cpu().numpy()
