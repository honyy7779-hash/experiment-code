"""Vectorized, synchronous node removals on independent duplex networks."""
import torch
from .graphs import cascade


def measures(ranks, costs):
    """ranks includes t=0. Entries after termination have zero incremental cost."""
    initial = ranks[0].clamp_min(1)
    audc = (ranks[1:].float() * costs).sum(0) / initial
    # Include the action that first crosses the threshold (Eq. 2).
    cstar = (costs * (ranks[:-1].long().square() > initial)).sum(0)
    return torch.stack((audc, cstar), -1)


class Environment:
    def __init__(self, raw, alive, cost="unit"):
        self.raw, self.alive, self.cost = raw, alive, cost
        self.edges, self.rank, self.alive = cascade(raw, alive)
        self.initial = self.rank.clamp_min(1)
        self.size = alive.sum(1).float().clamp_min_(1)
        self.deg = raw.bool().sum(-1, dtype=torch.float32)
        self.total = self.deg.sum(-1).clamp_min_(1)
        self.weight = None
        if cost == "degree":
            self.weight = self.deg / self.deg.amax(-1, keepdim=True).clamp_min(1)
            self.price = (self.deg / self.total.unsqueeze(-1)).mean(1)
        elif cost != "unit":
            raise ValueError(cost)
        self.covered = torch.zeros_like(self.total)
        self.count = torch.zeros_like(self.size)
        self.ids = torch.arange(raw.size(-1), device=raw.device)

    def info(self):
        return torch.cat(((self.count/self.size)[:, None], self.covered,
                          self.size.reciprocal().square()[:, None]), 1)

    def step(self, action):
        active = self.rank > 1
        chosen = action[:, None].eq(self.ids) & active[:, None]
        if self.cost == "unit":
            cost = active / self.size
        else:
            cost = self.price.gather(1, action[:, None]).squeeze(1) * active
        # Exclude edges lost to the cascade from the direct edge coverage feature.
        incident = self.edges.gather(2, action[:, None, None, None].expand(-1, 2, 1, self.ids.numel()))
        self.covered += incident.bool().sum((2, 3)) * (2 / self.total) * active[:, None]
        self.count += active
        self.alive = self.alive & ~chosen
        self.edges, self.rank, self.alive = cascade(self.edges, self.alive)
        return cost, -cost*self.rank/self.initial


@torch.no_grad()
def evaluate(model, graphs, cost, policy="md", details=False, generator=None):
    env = Environment(*graphs, cost)
    ranks = [env.rank]
    live = [env.alive.sum(1)] if details else None
    prices, actions = [], []
    for t in range(env.edges.size(-1)):
        if t % 8 == 0 and not (env.rank > 1).any().item():
            break
        if policy == "md":
            scores = model(env.edges, env.info(), env.weight)
        else:
            deg = env.edges.bool().sum(-1, dtype=torch.float32)
            if policy == "hda":
                scores = deg.amax(1)
            elif policy == "random":
                scores = torch.rand(deg[:, 0].shape, device=deg.device, generator=generator)
            else:
                raise ValueError(policy)
            scores.masked_fill_(deg[:, 0] == 0, -torch.inf)
        action = scores.argmax(-1)
        actions.append(action.masked_fill(env.rank <= 1, -1))
        price, _ = env.step(action)
        prices.append(price)
        ranks.append(env.rank)
        if details:
            live.append(env.alive.sum(1))
    ranks = torch.stack(ranks)
    prices = torch.stack(prices) if prices else ranks[:0].float()
    result = measures(ranks, prices)
    if details:
        return result, dict(ranks=ranks, costs=prices, live=torch.stack(live),
                            actions=torch.stack(actions) if actions else ranks[:0].long())
    return result
