"""On-policy PPO-Clip for the unmodified MultiDismantler environment and actor."""
from pathlib import Path
import sys
import torch
from torch import nn

BASE = Path(__file__).resolve().parents[2] / "MultiDismantler"
sys.path.insert(0, str(BASE))
from md.env import Environment
from md.graphs import generate
from md.model import MultiDismantler


class ActorCritic(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.actor = MultiDismantler(dim)
        self.critic = nn.Sequential(nn.Linear(dim + 4, dim), nn.Tanh(), nn.Linear(dim, 1))
        # Read the existing two virtual-node embeddings before layer attention.
        # The actor and its state_dict remain compatible with baseline inference.
        self.actor.layer.register_forward_pre_hook(self._remember_state)

    def _remember_state(self, module, inputs):
        self.state = inputs[0]

    def forward(self, edges, info, weight, reconstruct=False):
        output = self.actor(edges, info, weight, reconstruct=reconstruct)
        logits, recon = output if reconstruct else (output, None)
        pooled = self.state.mean(1)
        self.state = None
        value = self.critic(torch.cat((pooled, info), 1)).squeeze(-1)
        return logits, value, recon


def gae(reward, value, valid, gamma, lam):
    """Complete episodes, with a zero bootstrap at every terminal boundary."""
    value = value.masked_fill(~valid, 0)
    next_value = torch.zeros_like(value[0])
    tail = torch.zeros_like(next_value)
    advantages = []
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * next_value - value[t]
        tail = (delta + gamma * lam * tail).masked_fill(~valid[t], 0)
        advantages.append(tail)
        next_value = value[t]
    advantage = torch.stack(advantages[::-1])
    return advantage, advantage + value


@torch.no_grad()
def rollout(net, args):
    raw, alive = generate(args.envs, 50, low=30, k=None if args.cost == "unit" else 6.)
    env = Environment(raw, alive, args.cost)
    rows = []
    for t in range(raw.size(-1)):
        valid = env.rank > 1
        if t and t % 8 == 0 and not valid.any().item():
            break
        edges, info = env.edges, env.info()
        logits, value, _ = net(edges, info, env.weight)
        # Finished rows have no legal action. They are discarded before SGD.
        logits = logits.masked_fill(~valid[:, None], 0)
        action = torch.multinomial(logits.softmax(1), 1)
        logp = logits.log_softmax(1).gather(1, action).squeeze(1)
        _, reward = env.step(action[:, 0])
        rows.append((edges, info, action[:, 0], logp, reward, value, valid))
    edges, info, action, logp, reward, value, valid = map(torch.stack, zip(*rows))
    adv, returns = gae(reward, value, valid, args.gamma, args.lam)
    t, i = valid.nonzero(as_tuple=True)
    data = dict(edges=edges[t, i], info=info[t, i], action=action[t, i],
                old_logp=logp[t, i], advantage=adv[t, i], returns=returns[t, i])
    if env.weight is not None:
        data["weight"] = env.weight[i]
    return data


def objective(logits, actions, old_logp, advantage, clip):
    logs = logits.log_softmax(1)
    entropy = -(logs.exp() * logs.masked_fill(torch.isneginf(logs), 0)).sum(1).mean()
    diff = logs.gather(1, actions[:, None]).squeeze(1) - old_logp
    ratio = diff.exp()
    gain = torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)
    with torch.no_grad():
        kl = (ratio - 1 - diff).mean()
        clipped = ((ratio - 1).abs() > clip).float().mean()
    return -gain.mean(), entropy, kl, clipped


class PPO:
    fields = ("policy_loss", "value_mse", "entropy", "approx_kl", "clip_fraction", "recon")

    def __init__(self, net, args):
        self.net, self.args = net, args
        self.opt = torch.optim.Adam(net.parameters(), lr=args.lr, fused=True, capturable=not args.eager)
        self.stats = torch.zeros(len(self.fields), device="cuda")
        self.batch = None
        self.graph = None
        self.updates = 0

    def _update(self):
        b, a = self.batch, self.args
        logits, value, recon = self.net(b["edges"], b["info"], b.get("weight"), reconstruct=True)
        adv = b["advantage"]
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1.e-8)
        policy, entropy, kl, clipped = objective(logits, b["action"], b["old_logp"], adv, a.clip)
        mse = (value - b["returns"]).square().mean()
        loss = policy + a.vf * mse - a.entropy * entropy + 1.e-3 * recon
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), a.max_grad_norm)
        self.opt.step()
        self.stats += torch.stack((policy, mse, entropy, kl, clipped, recon)).detach()

    def step(self, data, indices):
        # Static input storage for capture, refreshed on every minibatch.
        if self.batch is None:
            self.batch = {k: v.index_select(0, indices) for k, v in data.items()}
        else:
            for k, v in data.items():
                torch.index_select(v, 0, indices, out=self.batch[k])
        if self.args.eager or self.updates < 3:
            self._update()
        else:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                    self._update()
            self.graph.replay()
        self.updates += 1
