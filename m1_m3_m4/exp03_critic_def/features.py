"""Critic-only measurements from the existing weighted communication simulator."""
import sys
from pathlib import Path
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'exp02_total_conductance_ppo'
sys.path.insert(0, str(PREV))
from train import ActorCritic, Standard, Communication, read, evaluate, PPO, gae, digest, sha, ROOT, M3, M4, SEEDS, METRICS

# Preserve the common prefix of the critic inputs across nested ablations.
FIELDS = {'A': (), 'B': ('F_t',), 'D': ('F_t','D_t'), 'E': ('F_t','D_t','P_t'),
          'F': ('F_t','D_t','P_t','control','data')}
GROUPS = ('D','E','F')
BASELINES = {'A':'standard','B':'asymmetric'}


class CriticSignals(Communication):
    def fused_total(self, c):
        # Called once per state by Communication, including the initial state.
        # Reuse the same layer-specific solves as the original reward.
        self.current = c
        return super().fused_total(c)

    def signals(self, group):
        c = self.current
        x,y = (c/self.scale[:,:,None,None]).unbind(1)
        mismatch = (x-y).abs().sum((1,2))/(x+y).sum((1,2)).clamp_min(1e-30)
        out = [self.f, mismatch]
        if group in ('E','F'):
            pairs = self.size.double()*(self.size-1)
            out.append(((x>0)&(y>0)).sum((1,2))/pairs)
            if group == 'F':
                out.extend((c.sum((2,3))/pairs[:,None]).unbind(1))
        assert len(out)==len(FIELDS[group])
        return torch.stack(out,1).float()


class MultiCritic(ActorCritic):
    def __init__(self, dim, group):
        super().__init__(dim)
        layer = self.critic[0]
        extra = len(FIELDS[group])-1
        layer.weight = nn.Parameter(nn.functional.pad(layer.weight.detach(), (0,extra)))
        layer.in_features += extra
