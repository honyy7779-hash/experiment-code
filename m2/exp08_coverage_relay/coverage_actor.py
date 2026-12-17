"""Topology-only third-round mechanisms and the historical Local controls."""
import torch
from torch import nn
from torch.nn import functional as F
from m2.exp07_relation_attention.relation import RelationActor, second
from m2.exp02_multiscale_paths.path_actor import PathActor, Wedges, direct_weights, encode

FIRST=tuple('ABCDEFG')
RELAY=('Q','BQ','CQ')
LOCAL=('UnitLocal','Local')
GROUPS=FIRST+RELAY+LOCAL


def unit_relay(a):
    """Each unit-weight wedge i-v-j earns 1/(2*Aij + common_ij)."""
    n=a.size(-1)
    count=a@a
    mask=~torch.eye(n,device=a.device,dtype=torch.bool)
    shares=mask/(count+2*a).clamp_min(1)
    return .5*((a@shares)*a).sum(-1,keepdim=True)


def scaled_relay(a):
    q=unit_relay(a)
    peak=a.sum(-1,keepdim=True).amax(-2,keepdim=True).clamp_min(1)
    return q*(peak/q.amax(-2,keepdim=True).clamp_min(1))


def factors(a,code):
    """Return averaging weights and post-fusion multiplier independently."""
    d=a.sum(-1,keepdim=True)
    if code in ('B','BQ'):
        return a,d
    p=a+.5*second(a).float()
    mass=p.sum(-1,keepdim=True)
    if code=='E':
        return p,mass
    if code=='D':
        return p,d
    if code=='F':
        mass=torch.stack((mass[:,0],d[:,1]),1)
    elif code=='G':
        mass=torch.stack((d[:,0],mass[:,1]),1)
    elif code not in ('C','CQ'):
        raise ValueError(code)
    return a,mass


class Mechanism(RelationActor):
    """Preserve N0/R0 forward, including the original readout and virtual nodes."""
    def __init__(self,code,dim=32):
        if code not in FIRST+RELAY:
            raise ValueError(code)
        # Q uses the same original third-round hook without allocating R0 parameters.
        super().__init__('N0' if code in ('A','Q') else 'R0',dim)
        self.code=code
        if code=='Q':
            self.group='Q'
        if code in RELAY:
            self.q_out=nn.Linear(1,dim,bias=False)
            nn.init.zeros_(self.q_out.weight)

    def messages(self,a,h,p):
        if self.code=='Q':
            return self.q_out(scaled_relay(a))
        w,mass=factors(a,self.code)
        x=self.sender(h).tanh()
        mean=(w@x)/w.sum(-1,keepdim=True).clamp_min(1)
        gate=self.receiver(torch.cat((h,h.flip(1)),-1)).sigmoid()
        msg=mass*self.pair(mean,mean.flip(1),(mass.flip(1)>0).float())
        delta=self.out(gate*msg)
        if self.code in ('BQ','CQ'):
            delta=delta+self.q_out(scaled_relay(a))
        return delta


class LocalInputs:
    """Historical W,T,q encoding. The environment always receives true weights."""
    def __init__(self,code,edges,control):
        self.control=control if code=='Local' else torch.ones_like(control)
        self.index=Wedges(direct_weights(edges,self.control))

    def __call__(self,edges):
        return encode(direct_weights(edges,self.control),None,self.index,'local')


def make_actor(code,dim=32):
    return PathActor(dim) if code in LOCAL else Mechanism(code,dim)
