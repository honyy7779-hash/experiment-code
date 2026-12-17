"""Pairwise conductance paths on an undirected, positively weighted duplex."""
import torch
from torch import nn
from torch.nn import functional as F

from MultiDismantler.md.model import MultiDismantler


def direct_weights(edges, control):
    """Apply the current post-cascade topology, including padded/removed nodes."""
    if edges.ndim != 4 or edges.size(1) != 2 or control.shape != edges[:, 0].shape:
        raise ValueError("Expected [B,2,N,N] edges and [B,N,N] control weights")
    return torch.stack((control.double() * edges[:, 0], edges[:, 1].double()), 1)


class Wedges:
    """Enumerate unordered neighbor pairs once for an episode with fixed weights.

    The edge mask may only lose edges. Each record represents i-k-j with i < j.
    Storage is proportional to sum_k choose(deg(k), 2), without an N^3 tensor.
    """
    def __init__(self, w):
        self.shape = w.shape
        n = w.size(-1)
        a = w.reshape(-1, n)
        row, col = (a > 0).nonzero(as_tuple=True)
        deg = (a > 0).sum(-1)
        # For each left neighbor, enumerate only later neighbors in its row.
        start = deg.cumsum(0) - deg
        pos = torch.arange(len(row), device=w.device)
        count = start[row] + deg[row] - pos - 1
        left = torch.repeat_interleave(pos, count)
        offset = torch.arange(len(left), device=w.device) - (count.cumsum(0)-count)[left]
        right = left + 1 + offset
        k, i, j = row[left], col[left], col[right]
        self.relay = k
        self.ki, self.kj = k*n+i, k*n+j
        self.pair = (k//n*n + i)*n + j
        u, v = w.flatten()[self.ki], w.flatten()[self.kj]
        self.series = u*v/(u+v)

    def local(self, w):
        """Return the two-hop increment T and each relay's sum of shares in W+T."""
        if w.shape != self.shape:
            raise ValueError("Wedge index and graph batch differ")
        active = w.flatten() > 0
        current = self.series * (active[self.ki] & active[self.kj])
        upper = w.new_zeros(w.numel()).scatter_add_(0, self.pair, current).view_as(w)
        two = upper + upper.transpose(-1, -2)
        b = w + two
        share = current / b.flatten()[self.pair].clamp_min(torch.finfo(w.dtype).tiny)
        relay = w.new_zeros(w.numel()//w.size(-1)).scatter_add_(0, self.relay, share)
        return two, relay.view(w.shape[:-1])


def two_hop_bound(w):
    """Exact local conductance B^(2) for a batch of symmetric weight matrices."""
    w = w.double()
    return w + Wedges(w).local(w)[0]


def encode(w, effective, wedges, mode="full"):
    """Pack three pair matrices and two per-node features for PPO minibatches."""
    if mode not in ("direct", "local", "full"):
        raise ValueError(mode)
    deg = (w > 0).sum(-1, keepdim=True)
    peak = deg.amax(-2, keepdim=True).clamp_min(1)
    # Put path messages on a scale comparable to the original neighbor sum.
    def scale(x):
        return x * (peak / x.sum(-1, keepdim=True).amax(-2, keepdim=True).clamp_min(1.))

    two = extra = torch.zeros_like(w)
    relay = reach = torch.zeros_like(deg, dtype=w.dtype)
    if mode != "direct":
        two, share = wedges.local(w)
        relay = scale(share.unsqueeze(-1))
    if mode == "full":
        # Only the marginal gain beyond the local subnetwork. This includes
        # interactions between paths and is not a count of longer paths.
        extra = (effective - (w + two)).clamp_min(0)
        live = (deg > 0).sum(-2, keepdim=True)
        reach = (effective > 0).sum(-1, keepdim=True).double() / (live-1).clamp_min(1)
        reach = reach * peak
    # [B,2,3N+2,N]. The last two rows are node attributes, not virtual edges.
    return torch.cat((w, scale(two), scale(extra), relay.mT, reach.mT), -2).float()


class PathActor(MultiDismantler):
    """Learn independent linear maps for each scale, shared across layers/hops."""
    def __init__(self, dim=32, hops=3):
        super().__init__(dim, hops)
        self.path_mix = nn.Parameter(torch.zeros(dim, 3*dim+2))

    def forward(self, edges, info, weight, reconstruct=False):
        b, _, n, _ = edges.shape
        if info.shape != (b, 4) or weight.shape != (b, 2, 3*n+2, n):
            raise ValueError("Expected four public fields and matching packed paths")
        adj = edges.float()
        deg = adj.sum(-1)
        base = F.pad(torch.cat((adj, (deg > 0).unsqueeze(-2)), -2), (0, 1)).flatten(0, 1)
        paths, attributes = weight.flatten(0, 1).split((3*n, 2), dim=1)

        def aggregate(h):
            msg = torch.bmm(paths, h[:, :n]).view(2*b, 3, n, self.dim)
            msg = msg.transpose(1, 2).flatten(2)
            delta = F.linear(torch.cat((msg, attributes.mT), -1), self.path_mix)
            return torch.bmm(base, h) + F.pad(delta, (0, 0, 0, 1))

        # Preserve the original node features, virtual node, layer attention,
        # action mask and reconstruction on the actual binary edges.
        return self.score(deg, info, None, aggregate, adj if reconstruct else None)
