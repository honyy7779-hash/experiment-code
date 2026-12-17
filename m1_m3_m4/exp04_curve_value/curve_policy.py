"""Same Actor and pre-action information as E. Replace only the value decoder."""
from pathlib import Path
import sys
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=HERE.parent/'exp03_critic_def'
MODULE=ROOT/'m3/exp03_curve_value'
sys.path[:0]=[str(PREV),str(MODULE)]
from features import (CriticSignals, MultiCritic, SEEDS, METRICS, FIELDS, PPO,
                      digest, read, sha, evaluate)
from ppo import objective
from curve import CurveHead, future_labels, curve_loss, advantages

GROUPS=('direct','monotone')
K=50


class CurvePolicy(MultiCritic):
    def __init__(self,dim,mode,horizon=K):
        super().__init__(dim,'E')
        with torch.random.fork_rng(devices=[]):
            head=CurveHead(dim,mode,horizon)
        head.hidden[0].load_state_dict(self.critic[0].state_dict())
        self.critic=head

    def forward(self,edges,info,n0,reconstruct=False):
        if edges.shape[-1]>self.critic.horizon:
            raise ValueError('training graph exceeds the configured prediction horizon')
        out=self.actor(edges,info[:,:4].contiguous(),None,reconstruct=reconstruct)
        logits,recon=out if reconstruct else (out,None)
        state=torch.cat((self.state.mean(1),info),1)
        self.state=None
        live=edges[:,0].any(2).sum(1)
        v,pred=self.critic(state,info[:,4],n0,live)
        return logits,v,pred,recon


@torch.no_grad()
def rollout(net,graphs,a,diagnostic=False,cut=None):
    env=CriticSignals(*graphs)
    n0=env.n0.float()
    rows=[]
    for j in range(min(cut if cut is not None else graphs[0].size(-1),graphs[0].size(-1))):
        active=env.f>0
        if j%8==0 and not active.any().item():
            break
        edges=env.edges
        info=torch.cat([env.info(),env.signals('E')],1)
        logits,v,_,_=net(edges,info,n0)
        logits=logits.masked_fill(~active[:,None],0)
        action=torch.multinomial(logits.softmax(1),1)
        logp=logits.log_softmax(1).gather(1,action).flatten()
        reward=env.step(action[:,0]).float()
        rows.append((edges,info,action[:,0],logp,v,reward,active,env.f.float(),active&(env.f==0)))
    edges,info,action,logp,v,r,valid,after,terminal=map(torch.stack,zip(*rows))
    if not torch.isfinite(r).all():
        raise FloatingPointError('invalid rewards')
    bootstrap=torch.zeros_like(n0)
    if (env.f>0).any():
        if cut is None:
            raise RuntimeError('incomplete episode without explicit cutoff')
        last=torch.cat([env.info(),env.signals('E')],1)
        bootstrap=net(env.edges,last,n0)[1].masked_fill(env.f==0,0.)
    adv,ret=advantages(r,v,valid,terminal,bootstrap,a.lam)
    target,known=future_labels(after,valid,terminal,net.critic.horizon)
    t,i=valid.nonzero(as_tuple=True)
    data=dict(edges=edges[t,i],info=info[t,i],n0=n0[i],action=action[t,i],
              old_logp=logp[t,i],advantage=adv[t,i],returns=ret[t,i],target=target,known=known)
    if diagnostic:
        return data,(r,valid,terminal,after,v,bootstrap)
    return data


class CurvePPO(PPO):
    fields=PPO.fields+('curve_mse',)
    def _update(self):
        b,a=self.batch,self.args
        logits,value,pred,recon=self.net(b['edges'],b['info'],b['n0'],reconstruct=True)
        adv=b['advantage']
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1.e-8)
        policy,entropy,kl,clipped=objective(logits,b['action'],b['old_logp'],adv,a.clip)
        mse=(value-b['returns']).square().mean()
        fit=curve_loss(pred,b['target'],b['known'])
        loss=policy+a.vf*mse+a.curve_coef*fit-a.entropy*entropy+1.e-3*recon
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),a.max_grad_norm)
        self.opt.step()
        self.stats+=torch.stack((policy,mse,entropy,kl,clipped,recon,fit)).detach()
