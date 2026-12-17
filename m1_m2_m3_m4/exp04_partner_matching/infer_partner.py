"""Stateful actor-only inference on stable public graphs. No reward or critic."""
import argparse
from pathlib import Path

import torch

from partner_policy import ROOT, Inputs, MatchingActor, PAIR
from electric import conductance
from functional import peel


class Predictor:
    """Create once per batch of episodes. Call exactly once per stable state."""
    def __init__(self, checkpoint, initial_edges, control, seed=None):
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
        cfg = saved['config']
        group = cfg['group']
        self.actor = MatchingActor(group, cfg['dim']).to(initial_edges.device).eval()
        self.actor.load_state_dict(saved['model'])
        self.inputs = Inputs(initial_edges, control, group,
                             cfg['evaluation_seed'] if seed is None else seed)
        self.scale = None
        if group in PAIR:
            c = conductance(initial_edges, control.double())
            self.scale = c.sum((2,3)) / (c>0).sum((2,3)).clamp_min(1)
            self.scale = self.scale.clamp_min(1e-30)[:,:,None,None]

    @torch.no_grad()
    def __call__(self, edges, info):
        c = None
        if self.scale is not None:
            c = conductance(edges, self.inputs.control.double()) / self.scale
        packed = self.inputs(edges, c)
        logits = self.actor(edges, info, packed)
        return logits.argmax(1).masked_fill(~logits.isfinite().any(1), -1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path,nargs='?',default=Path('runs/main/sample/2026/best.pt'))
    args = p.parse_args()
    data = torch.load(ROOT/'m1_m4/exp01_factorial/data/val_uv.pt',map_location='cpu',weights_only=True)
    raw, alive, control = (t[:8] for t in data)
    edges,_ = peel(raw,alive)
    info = torch.zeros(len(raw),4)
    info[:,3] = alive.sum(1).float().reciprocal().square()
    predictor = Predictor(args.checkpoint,edges,control)
    print('First validation actions',predictor(edges,info).tolist())
