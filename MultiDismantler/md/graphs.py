"""CUDA GMM sampler and exact mutual component refinement, two layers."""
import ctypes
import hashlib
import math
import os
from pathlib import Path
import subprocess
from functools import lru_cache

import torch


@lru_cache(None)
def _library(capability):
    source = Path(__file__).with_name("cascade.cu")
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    cache = Path.home() / ".cache" / "multidismantler"
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"cascade_{capability}_{key}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC",
                        "-arch=sm_" + capability, str(source), "-o", str(tmp)], check=True)
        tmp.replace(so)
    lib = ctypes.CDLL(str(so))
    fun = lib.cascade
    fun.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fun.restype = ctypes.c_int
    lib.sparse.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.aggregate.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    return lib


def kernels():
    return _library(''.join(map(str, torch.cuda.get_device_capability())))


def cascade(edges, alive):
    """Input [B,2,N,N] simple symmetric bool graphs, [B,N] bool mask.
    Return surviving edges, largest MCC size and minimum-id MCC labels (-1 if absent).
    """
    b, n = alive.shape
    if not (edges.is_cuda and edges.device == alive.device and
            edges.dtype == alive.dtype == torch.bool and edges.shape == (b, 2, n, n)
            and 0 < n <= 4096 and b > 0):
        raise ValueError("expected CUDA bool [B,2,N,N] and [B,N], 1 <= N <= 4096")
    edges, alive = edges.contiguous(), alive.contiguous()
    result = torch.empty_like(edges)
    labels = torch.empty_like(alive, dtype=torch.int32)
    rank = torch.empty(b, device=edges.device, dtype=torch.int32)
    with torch.cuda.device(edges.device):
        fun = kernels().cascade
        err = fun(*(x.data_ptr() for x in (edges, alive, result, labels, rank)),
                  b, n, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"CUDA cascade failed with code {err}")
    return result, rank, labels


def conditional_kappa(u, v, nu):
    """Conditional Pareto quantile in Hyperbolic.py, evaluated in log space.

    Solve y + a log(y) = phi + a log(phi) - log(v), a=nu/(1-nu).
    This avoids overflow in the original Lambert W expression.
    """
    if nu == 0:
        return v
    if nu == 1:
        return u
    a = nu / (1 - nu)
    phi = -u.log()
    rhs = phi + a * phi.log() - v.log()
    y = phi - v.log()
    for _ in range(10):
        y = torch.maximum(phi, y - (y + a * y.log() - rhs) * y / (y + a))
    t = (y.pow(1+a) - phi.pow(1+a)).clamp_min(0).pow(1/(1+a))
    return (-t).exp()


def generate(batch, n, *, low=None, kind="gmm", k=6., gamma=2.5, temp=.4,
             g=.5, nu=.2, generator=None, device="cuda"):
    """Pad random network sizes in [low,n] to n. k=None samples k independently in [2,10]."""
    if not (1 <= (low or n) <= n and 0 <= nu <= 1 and 0 <= g <= 1 and
            gamma > 2 and 0 < temp < 1 and (k is None or k > 0)):
        raise ValueError("invalid graph parameters")

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    size = torch.randint(low or n, n+1, (batch, 1), device=device, generator=generator)
    alive = torch.arange(n, device=device) < size
    mean = 2 + 8*rand(batch, 2, 1) if k is None else k
    if kind == "gmm":
        u, v = rand(2, batch, n).clamp_min_(1e-7).double()
        u2 = conditional_kappa(u, v, nu)
        kmin = mean * ((gamma-2)/(gamma-1))
        kap = (1 - torch.stack((u, u2), 1)).clamp_min_(1e-12).pow(1/(1-gamma)).float() * kmin
        theta = rand(batch, n)
        if g == 0:
            other = rand(batch, n)
        elif g == 1:
            other = theta
        else:
            sigma = (size/(4*math.pi)).clamp_max_(100) * (1/g - 1)
            bound = torch.erf(size / (math.sqrt(8)*sigma))
            offset = math.sqrt(2)*sigma*torch.erfinv((2*rand(batch,n)-1)*bound)
            other = (theta + offset/size).remainder_(1.)
        angle = torch.stack((theta, other), 1)
        delta = (angle.unsqueeze(-1)-angle.unsqueeze(-2)).abs_()
        distance = torch.minimum(delta, 1-delta) * size[:, None, :, None]
        mu = math.sin(math.pi*temp)/(2*math.pi*temp*mean)
        ratio = distance / ((mu*kap).unsqueeze(-1)*kap.unsqueeze(-2))
        prob = (1 + ratio.pow_(1/temp)).reciprocal_()
    elif kind == "er":
        prob = (mean / (size[:, None, :] - 1).clamp_min(1)).unsqueeze(-1)
    else:
        raise ValueError(kind)
    upper = (rand(batch, 2, n, n) < prob).triu_(1)
    upper &= alive[:, None, None, :]
    return upper | upper.transpose(-1,-2), alive
