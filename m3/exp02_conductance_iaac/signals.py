"""Pre-action duplex conductance features. All active edges have unit conductance."""
import torch

NAMES = ("F", "control", "data", "mismatch", "pairs")


@torch.no_grad()
def electrical(edges):
    """Effective conductance from (L + projector onto component constants)^(-1).

    Stable cascaded layers have the same component partition. Boolean closure
    uses only the first layer. Inactive vertices are isolated singleton blocks.
    """
    n = edges.shape[-1]
    eye = torch.eye(n, device=edges.device, dtype=torch.bool)
    connected = edges[:, 0] | eye
    for _ in range((n - 1).bit_length()):
        a = connected.float()
        connected = (a @ a) > 0
    proj = connected.double()
    proj = proj / proj.sum(-1, keepdim=True)
    lap = proj[:, None] - edges.double()
    lap.diagonal(dim1=-2, dim2=-1).add_(edges.sum(-1, dtype=torch.float64))
    inv, code = torch.linalg.inv_ex(lap.flatten(0, 1), check_errors=False)
    inv = inv.view_as(lap)
    diag = inv.diagonal(dim1=-2, dim2=-1)
    r = diag[..., None] + diag.unsqueeze(-2) - inv - inv.transpose(-1, -2)
    c = torch.where((connected & ~eye)[:, None], r.reciprocal(), 0.)
    c.masked_fill_(code.view(-1, 2, 1, 1) != 0, torch.nan)
    return c


def total(c, scale):
    x, y = (c / scale[..., None, None]).unbind(1)
    return (2*x*y / (x+y).clamp_min(1.e-30)).sum((1, 2))


@torch.no_grad()
def features(edges, episode, size, *, full=False, chunk=1024):
    """Rows ordered by time, then episode. First rows over all represented
    episodes must be at t=0. Missing episodes never have a valid action.
    """
    if not len(episode):
        return torch.empty((0, 5 if full else 1), device=edges.device)
    initial = torch.full((len(size),), len(episode), device=edges.device, dtype=torch.long)
    initial.scatter_reduce_(0, episode, torch.arange(len(episode), device=edges.device),
                            reduce="amin", include_self=True)
    chunk = max(chunk, len(size))
    scale = start = None
    out = []
    for j in range(0, len(episode), chunk):
        ids = episode[j:j+chunk]
        c = electrical(edges[j:j+chunk])
        if j == 0:
            # Missing episodes never index their placeholder reference row.
            ref = c[initial.clamp_max(len(c)-1)]
            scale = (ref.sum((2, 3)) / (ref > 0).sum((2, 3)).clamp_min(1)).clamp_min(1.e-20)
            start = total(ref, scale)
        f = total(c, scale[ids]) / start[ids].clamp_min(1.e-30)
        if not full:
            out.append(f[:, None])
            continue
        denom = (size[ids].double() * (size[ids]-1)).clamp_min(1)
        mean = c.sum((2, 3)) / denom[:, None]
        x, y = (c / scale[ids, :, None, None]).unbind(1)
        mismatch = (x-y).abs().sum((1, 2)) / (x+y).sum((1, 2)).clamp_min(1.e-30)
        pairs = ((x > 0) & (y > 0)).sum((1, 2)) / denom
        out.append(torch.stack((f, mean[:, 0], mean[:, 1], mismatch, pairs), 1))
    return torch.cat(out).float()
