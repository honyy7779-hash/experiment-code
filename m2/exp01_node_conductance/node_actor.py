"""One extra node feature per layer; the original degree and live flag stay intact."""
import torch
from torch import nn
from torch.nn import functional as F
from MultiDismantler.md.model import MultiDismantler


def node_conductance(effective):
    """effective: [batch, layer, node, node], zero diagonal and disconnected entries."""
    rows = effective.sum(-1)
    return (rows / rows.amax(-1, keepdim=True).clamp_min(1.e-30)).float()


class NodeActor(MultiDismantler):
    def __init__(self, dim=32, hops=3):
        super().__init__(dim, hops)
        # Adding a zero column preserves all original weights and RNG state.
        self.initial.weight = nn.Parameter(F.pad(self.initial.weight.detach(), (0,1)))
        self.initial.in_features = 3

    def score(self, deg, info, weight, aggregate, adj=None):
        # The inherited forward passes the cached node conductance as weight.
        if weight is None or weight.shape != deg.shape or info.shape[1] != 4:
            raise ValueError('NodeActor needs [B,2,N] conductance and [B,4] public state')
        b, _, n = deg.shape
        mask = deg > 0
        degree = deg / deg.amax(-1,keepdim=True).clamp_min(1)
        x = torch.stack((degree,mask.float(),weight*mask),-1)
        # The virtual node retains [1,1] with zero in the new channel.
        virtual = x.new_ones((b,2,1,3))
        virtual[...,2] = 0
        x = torch.cat((x,virtual),2).flatten(0,1)
        # Message passing, fusion, scoring and reconstruction match the original score().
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
