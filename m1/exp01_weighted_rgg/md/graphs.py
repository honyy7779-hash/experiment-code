"""Weighted control RGG, logical data graphs, and CUDA duplex dynamics."""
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
    source = Path(__file__).with_name("devices.cu")
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    cache = Path.home() / ".cache" / "multidismantler"
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"devices_{capability}_{key}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC",
                        "-arch=sm_" + capability, str(source), "-o", str(tmp)], check=True)
        tmp.replace(so)
    lib = ctypes.CDLL(str(so))
    lib.devices.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.devices.restype = ctypes.c_int
    return lib


def cascade(raw, alive):
    """Peel isolates to a fixed point. Compute LMCC on a separate partition."""
    b, n = alive.shape
    if not (raw.is_cuda and raw.device == alive.device and raw.dtype == torch.float32
            and alive.dtype == torch.bool and raw.shape == (b, 2, n, n)
            and 0 < n <= 4096 and b > 0):
        raise ValueError("expected CUDA float [B,2,N,N] and bool [B,N], 1 <= N <= 4096")
    raw, alive = raw.contiguous(), alive.contiguous()
    edges = torch.empty_like(raw)
    rank = torch.empty(b, device=raw.device, dtype=torch.int32)
    alive = alive.clone()
    with torch.cuda.device(raw.device):
        lib = _library(''.join(map(str, torch.cuda.get_device_capability())))
        err = lib.devices(*(x.data_ptr() for x in (raw, alive, edges, rank)),
                          b, n, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"CUDA devices failed with code {err}")
    return edges, rank, alive


def radius_for(size, k):
    # P(distance <= r) for two independent uniform points in a unit square, r <= 1.
    prob = k / (size - 1)
    lo, hi = torch.zeros_like(prob), torch.ones_like(prob)
    for _ in range(24):
        r = .5*(lo+hi)
        small = r.square() * (math.pi - 8*r/3 + .5*r.square()) < prob
        lo, hi = torch.where(small, r, lo), torch.where(small, hi, r)
    return .5*(lo+hi)


def control_layer(xy, radius):
    delta = xy.unsqueeze(2) - xy.unsqueeze(1)
    d2 = delta.square().sum(-1)
    r2 = radius.reshape(-1, 1, 1).square()
    adj = (d2 <= r2) / (1 + d2/r2)
    adj.diagonal(dim1=1, dim2=2).zero_()
    return adj


def preferential(noise, m, max_m):
    """Star seed on m+1 vertices, then m distinct older targets proportional to degree."""
    b, n, _ = noise.shape
    ids = torch.arange(n, device=noise.device)
    leaves = (ids > 0) & (ids <= m)
    a = torch.zeros_like(noise)
    a[:, :, 0] = leaves
    deg = leaves.float()
    deg[:, :1] = m
    # Exponential races draw a size-biased ordering without replacement.
    times = -noise.clamp_min_(1e-12).log_()
    slots = ids[:max_m]
    for i in range(2, n):
        targets = (times[:, i] / deg).topk(max_m, largest=False, sorted=True).indices
        take = ((i > m) & (slots < m)).float()
        a[:, i].scatter_add_(1, targets, take)
        deg.scatter_add_(1, targets, take)
        deg[:, i] += take.sum(-1)
    return a + a.transpose(1, 2)


def generate(batch, n, *, kind, low=None, k=6., generator=None, device="cuda",
             metadata=False):
    """Sample sizes [low,n]. Keep original N and degrees before initial failures."""
    lower = low or n
    if kind not in ("er", "ba") or not (2 <= lower <= n) or not (
            2 <= (10 if k is None else k) <= (lower-1)*(math.pi - 8/3 + .5)):
        raise ValueError("invalid data family, size or target degree")
    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    size = torch.randint(lower, n+1, (batch, 1), device=device, generator=generator)
    alive = torch.arange(n, device=device) < size
    mean = 2 + 8*rand(batch, 2) if k is None else torch.full((batch, 2), float(k), device=device)
    xy = rand(batch, n, 2)
    radius = radius_for(size, mean[:, :1])
    control = control_layer(xy, radius)
    noise = rand(batch, n, n)
    if kind == "er":
        upper = (noise < (mean[:, 1:] / (size-1)).unsqueeze(-1)).triu_(1)
        data = (upper | upper.transpose(1, 2)).float()
    else:
        m = (mean[:, 1:]/2).round().long().clamp_min_(1)
        data = preferential(noise, m, 5 if k is None else round(k/2))
    raw = torch.stack((control, data), 1)
    raw *= (alive.unsqueeze(-1) & alive.unsqueeze(-2)).unsqueeze(1)
    if metadata:
        return raw, alive, dict(xy=xy, radius=radius, target=mean, size=size)
    return raw, alive
