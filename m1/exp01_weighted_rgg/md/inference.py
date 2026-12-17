"""Weighted sparse evaluation using the original library only for LMCC measurement."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import torch

from .env import measures
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from MultiDismantler.md.sparse import SparseGraph, as_pairs


@lru_cache(None)
def kernels():
    source = Path(__file__).with_name("inference.cu")
    arch = ''.join(map(str,torch.cuda.get_device_capability()))
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    cache = Path.home() / ".cache" / "multidismantler"
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"inference_{arch}_{key}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC",
                        "-arch=sm_" + arch, str(source), "-o", str(tmp)], check=True)
        tmp.replace(so)
    lib = ctypes.CDLL(str(so))
    for fn, count in [(lib.peel, 2), (lib.aggregate, 3)]:
        fn.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*count + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


class Devices:
    def __init__(self, raw, cost):
        b, _, n, _ = raw.shape
        self.n, self.b = n, b
        self.mcc = SparseGraph(as_pairs(raw.bool()), b, n)
        self.live = self.mcc.alive
        self.deg = torch.empty_like(self.mcc.deg)
        self.strength = torch.empty_like(self.deg)
        # SparseGraph CSR rows and nonzero() share lexicographic [graph,layer,u,v] order.
        self.values = raw[raw != 0].contiguous()
        self.csr = [self.mcc.rows, self.mcc.col, self.values, self.live]
        original = self.mcc.original
        self.total = original.sum(-1).clamp_min(1)
        self.weight = self.price = None
        if cost == 'degree':
            self.weight = original / original.amax(-1, keepdim=True).clamp_min(1)
            self.price = (original / self.total.unsqueeze(-1)).mean(1)
        elif cost != 'unit':
            raise ValueError(cost)
        self.info = torch.zeros(b,4,device=raw.device)
        self.info[:,3] = 1/(n*n)
        self.count = torch.zeros(b,device=raw.device)
        self.peel()

    def peel(self):
        err = kernels().peel(*(x.data_ptr() for x in (*self.csr,self.deg,self.strength)),
                             self.b,self.n,torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"peel failed with code {err}")
        self.mcc.refine()

    def aggregate(self,h):
        h = h.contiguous()
        output = torch.empty_like(h)
        err = kernels().aggregate(*(x.data_ptr() for x in (*self.csr,h,output)),
                                  self.b,self.n,h.size(-1),torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"aggregate failed with code {err}")
        output[:,-1] = h[:,:-1].sum(1)
        return output

    def step(self,action):
        active = self.mcc.rank > 1
        idx = action[:,None]
        cost = active / self.n if self.price is None else self.price.gather(1,idx)[:,0]*active
        picked = self.deg.gather(2,idx[:,:,None].expand(-1,2,1)).squeeze(2)
        self.count += active
        self.info[:,0] = self.count / self.n
        self.info[:,1:3] += picked * (2/self.total) * active[:,None]
        self.live.scatter_(1,idx,self.live.gather(1,idx) & ~active[:,None])
        self.peel()
        return cost


@torch.no_grad()
def play_sparse(net, raw, cost, scripted=None):
    """Run on non-padded graphs. A scripted sequence is assessed in the same environment."""
    env = Devices(raw,cost)
    ranks = [env.mcc.rank.clone()]
    counts = [env.live.sum(1)]
    actions, prices, legal = [], [], []
    for t in range(env.n if scripted is None else len(scripted)):
        if scripted is None:
            if t % 8 == 0 and not (env.mcc.rank > 1).any().item():
                break
            action = net.score(env.strength,env.info,env.weight,env.aggregate).argmax(-1)
        else:
            action = scripted[t].clamp_min(0)
        active = env.mcc.rank > 1
        legal.append(~active | env.live.gather(1,action[:,None])[:,0])
        actions.append(action.masked_fill(~active,-1))
        prices.append(env.step(action))
        ranks.append(env.mcc.rank.clone())
        counts.append(env.live.sum(1))
    ranks = torch.stack(ranks)
    costs = torch.stack(prices) if prices else ranks[:0].float()
    actions = torch.stack(actions) if actions else ranks[:0].long()
    assert not legal or torch.stack(legal).all()
    if scripted is not None:
        assert torch.equal(actions,scripted)
    return measures(ranks,costs), dict(ranks=ranks, costs=costs, actions=actions,
                                       live=torch.stack(counts))
