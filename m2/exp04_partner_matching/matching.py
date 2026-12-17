"""Partner-aligned duplex features for the Local path encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from m2.exp02_multiscale_paths.path_actor import PathActor, Wedges, direct_weights, encode

PAIR = ('sample', 'shuffle', 'all')
GROUPS = ('reach', 'structure', *PAIR)
K = 8


def component_labels(edges):
    """Component minimum vertex id. No weights, inverses or rewards required."""
    n = edges.size(-1)
    paths = edges | torch.eye(n, device=edges.device, dtype=torch.bool)
    for _ in range((n-1).bit_length()):
        x = paths.float()
        paths = (x @ x) > 0
    return paths.int().argmax(-1)


def reach_features(labels):
    """Count layer and joint component memberships, excluding self."""
    n = labels.size(-1)
    def others(ids, size):
        counts = ids.new_zeros((*ids.shape[:-1], size))
        counts.scatter_add_(-1, ids, torch.ones_like(ids))
        return (counts.gather(-1, ids) - 1).float()
    c, d = others(labels, n).unbind(1)
    # Compress the joint ids by sorting, keeping the counting buffers linear.
    joint = labels[:, 0]*n + labels[:, 1]
    keys, order = joint.sort(-1)
    bins = F.pad((keys[:, 1:] != keys[:, :-1]).long().cumsum(-1), (1, 0))
    counts = others(bins, n)
    common = torch.empty_like(counts).scatter_(-1, order, counts)
    return common[:, None] / torch.stack((c+d-common, c, d), 1).clamp_min(1)


def overlaps(edges, two):
    """Four Jaccard indices for exact distances one and two."""
    c1, d1 = edges.unbind(1)
    c2, d2 = ((two > 0) & ~edges).unbind(1)
    return torch.stack([(c & d).sum(-1) / (c | d).sum(-1).clamp_min(1)
                        for c in (c1, c2) for d in (d1, d2)], 1)


class Inputs:
    def __init__(self, edges, control, group, seed=17041):
        if group not in GROUPS:
            raise ValueError(group)
        self.control, self.group = control, group
        self.index = Wedges(direct_weights(edges, control))
        self.rng = torch.Generator(device=edges.device).manual_seed(seed)

    def __call__(self, edges, strength=None):
        n = edges.size(-1)
        local = encode(direct_weights(edges, self.control), None, self.index, 'local')
        features = reach_features(component_labels(edges))
        if self.group != 'reach':
            features = torch.cat((features, overlaps(edges, local[:, :, n:2*n])), 1)
        parts = [local, features[:, None].expand(-1, 2, -1, -1)]
        if self.group in PAIR:
            parts.append(pack_pairs(local, strength, self.group, self.rng))
        return torch.cat(parts, 2)


class MatchingActor(PathActor):
    """Inject the two branches jointly before the final local update."""
    def __init__(self, group, dim=32):
        super().__init__(dim)
        if group not in GROUPS:
            raise ValueError(group)
        self.group = group
        self.width = 3 if group == 'reach' else 7
        if group in PAIR:
            self.pairs = Relations(dim)
        self.couple = nn.Linear(self.width + (4 if group in PAIR else 0), dim, bias=False)
        nn.init.zeros_(self.couple.weight)

    def forward(self, edges, info, weight, reconstruct=False):
        b, _, n, _ = edges.shape
        end = 3*n+2
        local, structure, pairs = weight.split((end, self.width, weight.size(2)-end-self.width), 2)
        paths, attributes = local.flatten(0, 1).split((3*n, 2), 1)
        adj = edges.float()
        deg = adj.sum(-1)
        base = F.pad(torch.cat((adj, (deg > 0).unsqueeze(-2)), -2), (0, 1)).flatten(0, 1)
        step = 0

        def aggregate(h):
            nonlocal step
            step += 1
            msg = torch.bmm(paths, h[:, :n]).view(2*b, 3, n, self.dim)
            msg = msg.transpose(1, 2).flatten(2)
            delta = F.linear(torch.cat((msg, attributes.mT), -1), self.path_mix)
            if step == self.hops:
                joint = structure[:, 0].mT
                if self.group in PAIR:
                    relation = self.pairs(h.view(b, 2, n+1, self.dim)[:, :, :n], pairs,
                                          local if self.group == 'all' else None)
                    joint = torch.cat((joint, relation), -1)
                delta = (delta.view(b, 2, n, self.dim) + self.couple(joint)[:, None]).flatten(0, 1)
            return torch.bmm(base, h) + F.pad(delta, (0, 0, 0, 1))

        return self.score(deg, info, None, aggregate, adj if reconstruct else None)


def pack_pairs(local, strength, group, rng):
    """Cache exact partner identities and path features for all four PPO epochs.

    Dimensions are [B, layer, channel*K, receiver]. Invalid slots have zero
    strength in both layers, including the diagonal and removed vertices.
    """
    n = local.size(-1)
    joint = (strength > 0).all(1)
    if group == 'all':
        return strength.float().masked_fill(~joint[:, None], 0.)
    k = min(n, K)
    priority = torch.rand(joint.shape, device=joint.device, generator=rng)
    values, ids = priority.masked_fill(~joint, -1).topk(k, -1, sorted=True)
    valid = values >= 0
    other = ids
    if group == 'shuffle':
        # One cycle over a uniformly random order. No fixed points for m>=2.
        m = valid.sum(-1, keepdim=True).clamp_min(1)
        shift = (torch.arange(k, device=ids.device) + 1) % m
        other = ids.gather(-1, shift)
    idx = torch.stack((ids, other), 1)
    fields = [idx.float(), *(x.gather(-1, idx) for x in
                             (local[:, :, :n], local[:, :, n:2*n], strength.float()))]
    packed = torch.cat(fields, -1)
    return packed.view(*idx.shape[:-1], 4, k).masked_fill(
        ~valid[:, None, :, None], 0.).flatten(-2).mT


class Relations(nn.Module):
    """Affine endpoint and path maps followed by a nonlinear aligned pair MLP."""
    def __init__(self, dim):
        super().__init__()
        self.endpoints = nn.ModuleList(nn.Linear(dim, 4) for _ in range(2))
        self.path = nn.ModuleList(nn.Linear(3, 2, bias=False) for _ in range(2))
        self.fuse = nn.Sequential(nn.Linear(8, 4), nn.SiLU(), nn.Linear(4, 4))

    def forward(self, h, pairs, local=None):
        b, _, n, _ = h.shape
        if local is None:
            ids, w, two, c = pairs.mT.chunk(4, -1)
        else:
            ids = None
            w, two, c = local[:, :, :n], local[:, :, n:2*n], pairs
        valid = c[:, 0] > 0
        embeddings = []
        for l in range(2):
            src, dst = self.endpoints[l](h[:, l]).chunk(2, -1)
            if ids is None:
                partner = dst[:, None]
            else:
                index = ids[:, l].long().flatten(1).unsqueeze(-1).expand(-1, -1, 2)
                partner = dst.gather(1, index).view(b, n, -1, 2)
            p = torch.stack((w[:, l], two[:, l], c[:, l]), -1)
            embeddings.append((self.path[l](p) + src[:, :, None] + partner).tanh())
        x, y = embeddings
        fused = self.fuse(torch.cat((x, y, (x-y).abs(), x*y), -1))
        return (fused * valid[..., None]).sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
