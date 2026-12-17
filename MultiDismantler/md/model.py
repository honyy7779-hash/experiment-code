"""Shared intra-layer message passing and the two attention mechanisms."""
import torch
from torch import nn
import torch.nn.functional as F


class MultiDismantler(nn.Module):
    def __init__(self, dim=32, hops=3):
        super().__init__()
        self.dim, self.hops = dim, hops
        self.initial = nn.Linear(2, dim, bias=False)
        self.neighbor = nn.Linear(dim, dim, bias=False)
        self.local = nn.Linear(dim, dim, bias=False)
        self.combine = nn.Linear(2*dim, dim, bias=False)
        self.project = nn.Linear(dim, dim)
        self.relation = nn.Linear(dim, 1)
        self.cross = nn.Linear(dim, 1, bias=False)
        self.hidden = nn.Linear(dim, dim//2, bias=False)
        self.readout = nn.Linear(dim//2 + 4, 1, bias=False)
        self.layer = nn.Sequential(nn.Linear(dim, 2*dim, bias=False), nn.ReLU(),
                                   nn.Linear(2*dim, 1, bias=False))
        # Auxiliary graph features should not dominate the initial action scores.
        with torch.no_grad():
            self.readout.weight[:, -4:].zero_()

    def forward(self, edges, info, weight=None, reconstruct=False):
        """info = [removed fraction, covered edge fractions (2), 1/N²]."""
        adj = edges.float()
        deg = adj.sum(-1)
        mask = deg > 0
        # Receiver rows, sender columns. Only the virtual node receives globally.
        a = F.pad(torch.cat((adj, mask.unsqueeze(-2)), -2), (0, 1)).flatten(0, 1)
        return self.score(deg, info, weight, lambda h: torch.bmm(a, h), adj if reconstruct else None)

    def score(self, deg, info, weight, aggregate, adj=None):
        b, _, n = deg.shape
        mask = deg > 0
        x = deg / deg.amax(-1, keepdim=True).clamp_min(1) if weight is None else weight
        x = torch.stack((x*mask, mask.float()), -1)
        x = F.pad(x, (0, 0, 0, 1), value=1.).flatten(0, 1)
        h = F.normalize(self.initial(x).relu(), dim=-1)
        for _ in range(self.hops):
            nb = self.neighbor(aggregate(h))
            h = self.combine(torch.cat((nb, self.local(h)), -1))
            h = F.normalize(h.relu(), dim=-1)
        h = self.project(h).tanh().view(b, 2, n+1, self.dim)
        # For two sources softmax([self, other])[1] = sigmoid(other-self).
        other = h.flip(1)
        cross = self.relation(h * other).sigmoid()
        own = self.relation(h.square()).sigmoid()
        z = F.normalize(h + (cross-own).sigmoid()*other, dim=-1)
        node, state = z[:, :, :-1], z[:, :, -1]
        # (node @ state.T) @ w = node * (state.T @ w), without N*d*d storage.
        hidden = self.hidden(node * self.cross(state).unsqueeze(-2)).relu()
        wedges = (deg * (deg-1)).sum(-1) * .5 * info[:, 3:4]
        aux = torch.stack((info[:, :1].expand(-1, 2), info[:, 1:3],
                           wedges, torch.ones_like(wedges)), -1)
        q_layer = F.linear(hidden, self.readout.weight[:, :-4]).squeeze(-1)
        q_layer = q_layer + F.linear(aux, self.readout.weight[:, -4:])
        q = (self.layer(state).softmax(1) * q_layer).sum(1)
        q = q.masked_fill(~mask[:, 0], -torch.inf)
        if adj is None:
            return q
        # 2 tr(ZᵀLZ) / directed edge count for each layer.
        lap = deg.unsqueeze(-1)*node - adj @ node
        recon = (2*(node*lap).sum((0, 2, 3)) / deg.sum((0, 2)).clamp_min(1)).sum()
        return q, recon
