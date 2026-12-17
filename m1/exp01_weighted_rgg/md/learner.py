"""Device-resident uniform replay and five-step DQN."""
import copy
import torch
from .env import Environment
from .graphs import generate


def multistep(rewards, steps=5):
    """Zero rewards after termination yield the correct truncated tail."""
    padded = torch.nn.functional.pad(rewards, (0, 0, 0, steps-1))
    return padded.unfold(0, steps, 1).sum(-1)


class Replay:
    def __init__(self, capacity, cost, n=50, device="cuda"):
        self.device, self.capacity = device, capacity
        self.pos = self.length = 0
        self.size = torch.zeros((), device=device, dtype=torch.long)
        self.data = {}
        def reserve(name, dtype, *shape):
            self.data[name] = torch.empty(capacity, *shape, device=device, dtype=dtype)
        for name in ("edges", "future"):
            reserve(name, torch.float32, 2, n, n)
        for name in ("info", "next_info"):
            reserve(name, torch.float32, 4)
        reserve("action", torch.long)
        reserve("reward", torch.float32)
        reserve("done", torch.bool)
        if cost == "degree":
            reserve("weight", torch.float32, 2, n)

    def add(self, data):
        count = len(data["action"])
        if count > self.capacity:
            raise ValueError("increase replay capacity or reduce environments")
        idx = (torch.arange(count, device=self.device) + self.pos) % self.capacity
        for k, target in self.data.items():
            target.index_copy_(0, idx, data[k])
        self.pos = (self.pos + count) % self.capacity
        self.length = min(self.length + count, self.capacity)
        self.size.fill_(self.length)
        return count

    def sample(self, batch):
        # The scalar length changes between CUDA Graph replays.
        idx = (torch.rand(batch, device=self.device) * self.size).long().minimum(self.size-1)
        return {k: t.index_select(0, idx) for k, t in self.data.items()}


@torch.no_grad()
def collect(net, replay, count, eps, cost, kind, generator, steps=5):
    raw, alive = generate(count, 50, low=30, kind=kind, generator=generator, k=None if cost == "unit" else 6.)
    env = Environment(raw, alive, cost)
    states, infos, acts, rewards, valid = [], [], [], [], []
    for t in range(50):
        if t and t % 8 == 0 and not (env.rank > 1).any().item():
            break
        states.append(env.edges)
        infos.append(env.info())
        valid.append(env.rank > 1)
        noise = torch.rand((count, 50), device=raw.device)
        random = noise.masked_fill(~env.edges[:, 0].any(-1), -torch.inf).argmax(1)
        if eps < 1:
            greedy = net(env.edges, infos[-1], env.weight).argmax(1)
            action = torch.where(torch.rand(count, device=raw.device) < eps, random, greedy)
        else:
            action = random
        acts.append(action)
        _, reward = env.step(action)
        rewards.append(reward)
    states = torch.stack(states + [env.edges])
    infos = torch.stack(infos + [env.info()])
    valid = torch.stack(valid + [env.rank > 1])
    t, i = valid[:-1].nonzero(as_tuple=True)
    nxt = (t+steps).clamp_max_(len(acts))
    data = dict(edges=states[t, i], info=infos[t, i], action=torch.stack(acts)[t, i],
                reward=multistep(torch.stack(rewards), steps)[t, i], future=states[nxt, i],
                next_info=infos[nxt, i], done=~valid[nxt, i])
    if env.weight is not None:
        data["weight"] = env.weight[i]
    return replay.add(data)


class Learner:
    def __init__(self, net, replay, batch, lr, capture=True):
        self.net = net
        self.target = copy.deepcopy(net).requires_grad_(False)
        self.replay, self.batch = replay, batch
        self.opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True, capturable=capture)
        self.stats = torch.zeros(2, device=replay.device)
        self.capture = capture
        self.graph = None
        self.updates = 0

    def _update(self):
        batch = self.replay.sample(self.batch)
        weight = batch.get("weight")
        q_next = self.target(batch["future"], batch["next_info"], weight).amax(-1)
        target = batch["reward"] + q_next.masked_fill(batch["done"], 0)
        scores, recon = self.net(batch["edges"], batch["info"], weight, reconstruct=True)
        pred = scores.gather(1, batch["action"][:, None]).squeeze(1)
        mse = (pred - target).square().mean()
        self.opt.zero_grad(set_to_none=True)
        (mse + 1.e-3 * recon).backward()
        self.opt.step()
        self.stats += torch.stack((mse.detach(), recon.detach()))

    def step(self):
        # Three real optimizer steps warm up CUDA libraries on a side stream.
        if self.capture and self.updates >= 3:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                    self._update()
            self.graph.replay()
        else:
            self._update()
        self.updates += 1
