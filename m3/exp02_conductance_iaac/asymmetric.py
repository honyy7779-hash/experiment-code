"""PPO with current F available to the training critic only."""
from pathlib import Path
import sys
import torch
from torch import nn
from signals import features

PREV = Path(__file__).resolve().parents[1] / "exp01_ppo"
sys.path.insert(0, str(PREV))
from ppo import ActorCritic as Standard, PPO, gae
from md.env import Environment
from md.graphs import generate


class ActorCritic(Standard):
    def __init__(self, dim):
        super().__init__(dim)
        # Same starting actor, value predictions and RNG as standard PPO.
        head = self.critic[0]
        head.weight = nn.Parameter(torch.nn.functional.pad(head.weight.detach(), (0, 1)))
        head.in_features += 1

    def forward(self, edges, info, weight, reconstruct=False):
        # PPO minibatches contain an extra column. Never forward it to actor.
        output = self.actor(edges, info[:, :4].contiguous(), weight, reconstruct=reconstruct)
        logits, recon = output if reconstruct else (output, None)
        value = self.critic(torch.cat((self.state.mean(1), info), 1)).squeeze(-1)
        self.state = None
        return logits, value, recon


@torch.no_grad()
def sample(net, graphs, cost, full=False):
    """Freeze policy over a rollout. Evaluate V afterwards on pre-action states."""
    env = Environment(*graphs, cost)
    rows = []
    for t in range(env.edges.size(-1)):
        valid = env.rank > 1
        if t and t % 8 == 0 and not valid.any().item():
            break
        edges, info = env.edges, env.info()
        logits = net.actor(edges, info, env.weight)
        pooled = net.state.mean(1)
        net.state = None
        logits = logits.masked_fill(~valid[:, None], 0)
        action = torch.multinomial(logits.softmax(1), 1)
        logp = logits.log_softmax(1).gather(1, action).squeeze(1)
        _, reward = env.step(action[:, 0])
        rows.append((edges, info, pooled, action[:, 0], logp, reward, valid))
    edges, info, pooled, action, logp, reward, valid = map(torch.stack, zip(*rows))
    t, i = valid.nonzero(as_tuple=True)
    edges = edges[t, i]
    x = features(edges, i, env.size, full=full)
    data = dict(edges=edges, info=info[t, i], action=action[t, i], old_logp=logp[t, i])
    if env.weight is not None:
        data["weight"] = env.weight[i]
    return data, pooled[t, i], x, reward, valid, t, i


@torch.no_grad()
def rollout(net, args):
    graphs = generate(args.envs, 50, low=30, k=None if args.cost == "unit" else 6.)
    data, pooled, x, reward, valid, t, i = sample(net, graphs, args.cost)
    data["info"] = torch.cat((data["info"], x), 1)
    value = torch.zeros_like(reward)
    value[t, i] = net.critic(torch.cat((pooled, data["info"]), 1)).flatten()
    adv, returns = gae(reward, value, valid, args.gamma, args.lam)
    data.update(advantage=adv[t, i], returns=returns[t, i])
    return data
