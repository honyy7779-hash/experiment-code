"""Value reconstruction with a finite loss-time distribution, gamma=1, unit cost."""
import torch
from torch import nn


class CurveHead(nn.Module):
    """The final loss logit is fixed to zero. Both variants have K-1 trainable outputs."""
    def __init__(self,dim,mode,horizon=50):
        super().__init__()
        if mode not in ('direct','monotone') or horizon<2:
            raise ValueError('invalid curve head')
        self.mode=mode
        self.horizon=horizon
        self.hidden=nn.Sequential(nn.Linear(dim+7,dim),nn.Tanh())
        self.out=nn.Linear(dim,horizon-1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer('steps',torch.arange(1,horizon+1))

    def forward(self,state,current,n0,live):
        # One action removes at least one live node. No communication at one node.
        # L is an upper bound from this state, never the observed trajectory length.
        limit=(live-1).clamp_min(1)[:,None]
        k=self.steps[None,:]
        raw=nn.functional.pad(self.out(self.hidden(state)),(0,1))
        raw=raw.masked_fill(k>=limit,0.)
        if self.mode=='monotone':
            p=raw.masked_fill(k>limit,-torch.inf).softmax(-1)
            tail=p[:,1:].flip(1).cumsum(1).flip(1)
            curve=current[:,None]*nn.functional.pad(tail,(0,1))
        else:
            # At initialization both decoders give the same linear decay.
            offset=((limit-k).clamp_min(1).float()/k).log()
            curve=current[:,None]*(raw+offset).sigmoid().masked_fill(k>=limit,0.)
        return -curve.sum(1)/n0,curve


def future_labels(after,valid,terminal,horizon):
    """[time,batch] -> [valid transitions,K]. Terminal tails are known zeros.
    Unobserved, right-censored values are NaN and never supervised.
    """
    if after.shape!=valid.shape or valid.shape!=terminal.shape:
        raise ValueError('inconsistent trajectory shapes')
    if (valid[1:] & ~valid[:-1]).any() or (terminal & ~valid).any():
        raise ValueError('a sequence must contain a single trajectory prefix')
    length=valid.long().sum(0)
    if (terminal[:-1]&valid[1:]).any() or (after[terminal]!=0).any():
        raise ValueError('invalid terminal transition')
    t,i=valid.nonzero(as_tuple=True)
    future=t[:,None]+torch.arange(horizon,device=t.device)
    seen=future<length[i,None]
    known=seen|terminal.any(0)[i,None]
    labels=after[future.clamp_max(len(after)-1),i[:,None]]
    labels=labels.masked_fill(~seen,0.).masked_fill(~known,torch.nan)
    return labels,known


def curve_loss(pred,target,known):
    # Replace unknowns before arithmetic to avoid NaN gradients.
    return ((pred-target.masked_fill(~known,0.)).square().masked_fill(~known,0.).sum(1)
            /known.sum(1).clamp_min(1)).mean()


def advantages(reward,value,valid,terminal,bootstrap,lam=.95):
    """GAE over an observed prefix. Bootstrap only via V of the last available state."""
    tail=torch.zeros_like(bootstrap)
    next_v=bootstrap
    out=[]
    for j in reversed(range(len(reward))):
        cont=~terminal[j]
        delta=reward[j]+next_v.masked_fill(~cont,0.)-value[j]
        tail=(delta+lam*tail.masked_fill(~cont,0.)).masked_fill(~valid[j],0.)
        next_v=torch.where(valid[j],value[j],next_v)
        out.append(tail)
    adv=torch.stack(out[::-1])
    return adv,adv+value
