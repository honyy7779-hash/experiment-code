"""Communication device cascade and aggregate conductance only."""
import torch
from core import Original
from electric import conductance


def peel(raw, live):
    """Remove simultaneous isolates in either layer until the mask stabilizes."""
    while True:
        keep = live & (raw & live[:, None, None, :]).any(-1).all(1)
        if torch.equal(keep, live):
            return raw & keep[:, None, :, None] & keep[:, None, None, :], keep
        live = keep


class Communication:
    info = Original.info

    def __init__(self, adj, alive, weights):
        self.edges, self.alive = peel(adj, alive)
        self.size = alive.sum(1).float()
        self.n0 = self.alive.sum(1).double()
        self.total = adj.sum((2,3),dtype=torch.float32).clamp_min_(1)
        self.covered = torch.zeros_like(self.total)
        self.count = torch.zeros_like(self.size)
        self.ids = torch.arange(adj.size(-1), device=adj.device)
        self.weights = weights.double()
        c = conductance(self.edges, self.weights)
        self.scale = c.sum((2,3)) / (c>0).sum((2,3)).clamp_min(1)
        self.initial = self.fused_total(c)
        if not (self.initial > 0).all():
            raise ValueError('initial communication must be positive')
        self.f = torch.ones_like(self.initial)

    def fused_total(self, c):
        x,y = (c/self.scale[:,:,None,None]).unbind(1)
        # Summing both orientations cancels the factor two of the harmonic mean.
        return (x*y/(x+y).clamp_min(1e-30)).sum((1,2))

    def step(self, action):
        active = self.f > 0
        incident = self.edges.gather(2,action[:,None,None,None].expand(-1,2,1,len(self.ids)))
        self.covered += incident.sum((2,3))*(2/self.total)*active[:,None]
        self.count += active
        keep = self.alive & ~(action[:,None].eq(self.ids) & active[:,None])
        self.edges, self.alive = peel(self.edges, keep)
        after = self.fused_total(conductance(self.edges, self.weights)) / self.initial
        self.f = after.masked_fill((after > self.f + 1.e-8) | (after < 0), torch.nan)
        return -self.f/self.n0


@torch.no_grad()
def evaluate(actor, graphs):
    env = Communication(*graphs)
    area = torch.zeros_like(env.f)
    for t in range(env.edges.size(-1)):
        if t % 8 == 0 and not (env.f > 0).any():
            break
        logits = actor(env.edges, env.info())
        area -= env.step(logits.argmax(1))
    if not ((env.f == 0) & torch.isfinite(area)).all():
        raise RuntimeError('invalid rollout')
    return area[:,None].cpu().numpy()
