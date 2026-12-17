"""Run a saved actor without constructing a critic or reading a reward signal."""
import argparse
from pathlib import Path

import torch

from path_policy import PathActor, Wedges, direct_weights, encode
from functional import peel
from electric import conductance


@torch.no_grad()
def predict(checkpoint, edges, info, control):
    """edges are stable Boolean adjacencies, info contains four public fields."""
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    cfg = state['config']
    actor = PathActor(cfg['dim']).to(edges.device).eval()
    actor.load_state_dict(state['model'])
    mode = cfg['group']
    w = direct_weights(edges, control)
    # The local and direct policies need no global solve at deployment.
    c = conductance(edges, control.double()) if mode == 'full' else None
    index = Wedges(w) if mode != 'direct' else None
    logits = actor(edges, info, encode(w, c, index, mode))
    return logits.argmax(1).masked_fill(~torch.isfinite(logits).any(1), -1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path, nargs='?', default=Path('runs/main/full/2026/best.pt'))
    args = p.parse_args()
    from path_policy import ROOT
    graphs = torch.load(ROOT/'m1_m4/exp01_factorial/data/val_uv.pt', map_location='cpu', weights_only=True)
    raw, alive, control = (t[:8] for t in graphs)
    edges, _ = peel(raw, alive)
    public = torch.zeros(len(raw), 4)
    public[:,3] = alive.sum(1).float().reciprocal().square()
    print('First action on each validation graph:', predict(args.checkpoint, edges, public, control).tolist())
