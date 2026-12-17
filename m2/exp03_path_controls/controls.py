"""Two feature ablations, a capacity control, and a unit-weight local control."""
import torch
from torch import nn
from torch.nn import functional as F

from MultiDismantler.md.model import MultiDismantler
from m2.exp02_multiscale_paths.path_actor import Wedges, direct_weights, encode


class LocalInputs:
    """Cache only the encoder-side branch conductances. Never modify simulator weights."""
    def __init__(self, edges, control, group):
        if group not in ('C', 'D', 'H'):
            raise ValueError(group)
        self.group = group
        self.control = torch.ones_like(control) if group == 'H' else control
        self.index = Wedges(direct_weights(edges, self.control))

    def __call__(self, edges):
        w = direct_weights(edges, self.control)
        packed = encode(w, None, self.index, 'local')
        n = edges.size(-1)
        if self.group == 'C':
            packed[:, :, -2].zero_()  # W,T only
        elif self.group == 'D':
            # Compute the relay denominator from all parallel paths before masking T.
            packed[:, :, n:2*n].zero_()
        return packed


class CapacityActor(MultiDismantler):
    """G uses only the original binary one-hop aggregation and node features."""
    def __init__(self, dim=32, hops=3):
        super().__init__(dim, hops)
        self.expand = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(),
                                    nn.Linear(dim, dim, bias=False))
        nn.init.zeros_(self.expand[-1].weight)

    def score(self, deg, info, weight, aggregate, adj=None):
        if weight is not None or info.shape != (len(deg), 4):
            raise ValueError('G requires only binary edges and four public fields')

        def expanded(h):
            summed = aggregate(h)
            # The virtual node keeps the original global sum, just as in Local.
            return summed + F.pad(self.expand(summed[:, :-1]), (0, 0, 0, 1))

        return super().score(deg, info, None, expanded, adj)
