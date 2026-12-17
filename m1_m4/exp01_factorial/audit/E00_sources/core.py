"""The sibling baseline owns all trainable modules and the entire optimizer."""
from pathlib import Path
import sys, json, time, hashlib
import torch
import numpy as np
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/'MultiDismantler'
sys.path.insert(0,str(BASE.parent))
from MultiDismantler.md.model import MultiDismantler
from MultiDismantler.md.learner import Learner, Replay, multistep
from MultiDismantler.md.graphs import generate as gmm, cascade as mutual
from MultiDismantler.md.env import Environment as Original, measures
from m1.md.graphs import generate, cascade as peel
CFG = json.loads((BASE/'runs/main/unit/config.json').read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def net_init():
    net=MultiDismantler(CFG['dim'])
    ck=torch.load(BASE/'runs/main/unit/best.pt',weights_only=True,map_location='cpu')
    assert ck['config']==CFG
    assert {k:v.shape for k,v in net.state_dict().items()}=={k:v.shape for k,v in ck['model'].items()}
    assert sum(x.numel() for x in net.parameters())==CFG['parameters']==7925
    return net.cuda()

def read(key):
    z=torch.load(HERE/'data'/(key+'.pt'),map_location='cpu',weights_only=True)
    return tuple(t.cuda() for t in z)

class Env(Original):
    def __init__(self,raw,alive,uv):
        self.uv=uv
        if uv:
            edges,rank,live=peel(raw.float(),alive)
            self.edges,self.rank,self.alive=edges.bool(),rank,live
            self.initial=self.rank.clamp_min(1)
            self.size=alive.sum(1).float()
            self.total=raw.sum((2,3),dtype=torch.float32).clamp_min_(1)
            self.covered=torch.zeros_like(self.total)
            self.count=torch.zeros_like(self.size)
            self.ids=torch.arange(raw.size(-1),device=raw.device)
            self.weight=None
        else:
            super().__init__(raw,alive,'unit')
    def advance(self,action,active):
        if not self.uv:
            structural=self.rank>1
            cost=super().step(action)[0]
            cont=(active & ~structural).nonzero().flatten()
            if cont.numel():
                a=self.edges[cont]
                chosen=action[cont]
                incident=a.gather(2,chosen[:,None,None,None].expand(-1,2,1,self.ids.numel()))
                self.covered[cont]+=incident.sum((2,3))*(2/self.total[cont,None])
                self.count[cont]+=1
                keep=self.alive[cont] & ~chosen[:,None].eq(self.ids[None,:])
                edges,_,live=peel(a.float(),keep)
                self.edges[cont]=edges.bool()
                self.alive[cont]=live
            return cost
        incident=self.edges.gather(2,action[:,None,None,None].expand(-1,2,1,self.ids.numel()))
        self.covered+=incident.sum((2,3))*(2/self.total)*active[:,None]
        self.count+=active
        keep=self.alive & ~(action[:,None].eq(self.ids)&active[:,None])
        edges,self.rank,self.alive=peel(self.edges.float(),keep)
        self.edges=edges.bool()
        return active/self.size
