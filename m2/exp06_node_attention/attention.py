"""Change only real-node fusion in the local 32-dimensional MGNN."""
import torch
from torch import nn
from torch.nn import functional as F
from md.model import MultiDismantler

FIRST = ('N0', 'N1', 'N2', 'N3')
FOLLOW = ('N4', 'M2', 'M4')
GROUPS = FIRST + FOLLOW
WIDE = ('N2','N4','M2','M4')
EARLY = ('N3','N4','M4')


class NodeAttention(MultiDismantler):
    def __init__(self, group, dim=32):
        if group not in GROUPS:
            raise ValueError(group)
        super().__init__(dim, 3)
        self.group = group
        self.trace = None
        if group in WIDE:
            # Bias would cancel in the score difference. The original relation
            # still computes scalar gates for the virtual vertices.
            self.channel = nn.Linear(dim, dim, bias=False)

    def original_gate(self, h):
        s = self.relation(h * h.flip(1))
        t = self.relation(h.square())
        return (s.sigmoid() - t.sigmoid()).sigmoid()

    def gate(self, h):
        if self.group in ('N0', 'N3'):
            return self.original_gate(h)
        if self.group == 'N1':
            return (self.relation(h*h.flip(1)) - self.relation(h.square())).sigmoid()
        g = self.channel(h * (h.flip(1)-h)).sigmoid()
        return g.mean(-1, keepdim=True) if self.group in ('M2','M4') else g

    def mix(self, h, step):
        g = self.gate(h)
        if self.trace is not None:
            self.trace[step] = g.detach()
        return F.normalize(h + g*h.flip(1), dim=-1)

    def forward(self, edges, info, weight=None, reconstruct=False):
        if weight is not None or info.shape != (len(edges),4):
            raise ValueError('Only binary edges and four public fields are allowed')
        # The original forward constructs the two binary aggregation matrices.
        return super().forward(edges, info, None, reconstruct)

    def score(self, deg, info, weight, aggregate, adj=None):
        if self.group == 'N0' and self.trace is None:
            return super().score(deg, info, weight, aggregate, adj)
        b, _, n = deg.shape
        mask = deg > 0
        x = deg / deg.amax(-1, keepdim=True).clamp_min(1)
        x = torch.stack((x*mask, mask.float()), -1)
        x = F.pad(x, (0,0,0,1), value=1.).flatten(0,1)
        h = F.normalize(self.initial(x).relu(), dim=-1)
        for step in range(1, self.hops+1):
            nb = self.neighbor(aggregate(h))
            h = self.combine(torch.cat((nb, self.local(h)), -1))
            h = F.normalize(h.relu(), dim=-1)
            if self.group in EARLY and step < self.hops:
                h = h.view(b,2,n+1,self.dim)
                h = torch.cat((self.mix(h[:,:,:n],step), h[:,:,n:]), 2).flatten(0,1)
        h = self.project(h).tanh().view(b,2,n+1,self.dim)
        node = self.mix(h[:,:,:n],self.hops)
        v = h[:,:,n:]
        state = F.normalize(v + self.original_gate(v)*v.flip(1),dim=-1).squeeze(2)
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
