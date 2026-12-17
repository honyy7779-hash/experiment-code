"""GPU-only sparse inference. Global IDs are graph_id * n + local_id."""
import torch
from .graphs import kernels
from .env import measures


def as_pairs(adj):
    """Convert a batch of dense graphs to a disjoint union of undirected edges."""
    n = adj.shape[-1]
    b, layer, u, v = adj.triu(1).nonzero(as_tuple=True)
    return torch.stack((layer, b*n+u, b*n+v))


def edge_costs(pairs, n, actions):
    """Paper Eq. (1) degree cost. Charge each raw edge to its first removed endpoint."""
    steps, b = actions.shape
    device = actions.device
    order = torch.full((b, n+1), steps, device=device, dtype=torch.long)
    times = torch.arange(steps, device=device).expand(b, -1)
    order.scatter_reduce_(1, actions.T.masked_fill(actions.T < 0, n), times, reduce="amin")
    order = order[:, :n].reshape(-1)
    _, u, v = pairs.long()
    first = torch.minimum(order[u], order[v])
    counts = torch.zeros(b*(steps+1), device=device)
    counts.scatter_add_(0, (u//n)*(steps+1)+first, torch.ones_like(first, dtype=torch.float32))
    counts = counts.view(b, steps+1)
    return (counts[:, :steps] / counts.sum(1, keepdim=True).clamp_min(1)).T


class SparseGraph:
    """Paired CSR layers, using the same partition for masking rows in each layer."""
    def __init__(self, pairs, b, n):
        if not (pairs.is_cuda and pairs.ndim == 2 and pairs.size(0) == 3
                and pairs.dtype in (torch.int32, torch.int64) and b > 0 and n > 0):
            raise ValueError("expected a CUDA int edge list of shape [3,E]")
        layer, u, v = pairs.long()
        if ((layer < 0) | (layer > 1) | (u < 0) | (v >= b*n) | (u >= v)
                | (u//n != v//n)).any().item():
            raise ValueError("invalid layer, endpoint or batch index")
        self.b, self.n, self.device = b, n, pairs.device
        self.pairs = pairs.int().contiguous()
        self.alive = torch.ones((b, n), device=pairs.device, dtype=torch.bool)
        self.group = torch.zeros((b, n), device=pairs.device, dtype=torch.int32)
        self.scratch = torch.empty(b*n+2, device=pairs.device, dtype=torch.int32)
        self.rank = torch.empty(b, device=pairs.device, dtype=torch.int32)
        self.deg = torch.empty(b, 2, n, device=pairs.device)
        # Row order matches [B, 2, N]. Col indices stay local.
        offset = (u//n+layer)*n
        row = torch.cat((offset+u, offset+v))
        col = torch.cat((v % n, u % n))
        order = (row*n + col).argsort()
        self.col = col[order].int()
        counts = torch.zeros(b*2*n+1, dtype=torch.int32, device=pairs.device)
        counts[1:].scatter_add_(0, row, torch.ones_like(row, dtype=torch.int32))
        self.rows = counts.cumsum(0, dtype=torch.int32)
        self.original = counts[1:].view(b, 2, n).float()
        self.refine()

    def refine(self):
        with torch.cuda.device(self.device):
            err = kernels().sparse(
                self.pairs.data_ptr(), self.alive.data_ptr(), self.group.data_ptr(),
                self.scratch.data_ptr(), self.rank.data_ptr(), self.deg.data_ptr(),
                self.b, self.n, self.pairs.size(1), torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"CUDA cooperative refinement failed ({err})")

    def aggregate(self, h):
        if h.shape[:2] != (2*self.b, self.n+1) or h.device != self.device or h.dtype != torch.float32:
            raise ValueError("expected contiguous FP32 state on graph device")
        h = h.contiguous()
        output = torch.empty_like(h)
        with torch.cuda.device(self.device):
            err = kernels().aggregate(
                self.rows.data_ptr(), self.col.data_ptr(), self.group.data_ptr(), h.data_ptr(),
                output.data_ptr(), self.b, self.n, h.size(2), torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"CUDA CSR aggregation failed ({err})")
        # Isolates have zero features throughout the bias-free message passing.
        output[:, -1] = h[:, :-1].sum(1)
        return output

    def remove(self, action, active):
        self.alive.scatter_(1, action[:, None],
                            self.alive.gather(1, action[:, None]) & ~active[:, None])
        self.refine()


@torch.no_grad()
def evaluate_sparse(model, pairs, n, cost, policy="md", b=1, generator=None, capture=True):
    """Return GPU metrics and full traces. Padding after termination uses action -1."""
    if policy not in ("md", "hda", "random") or cost not in ("unit", "degree"):
        raise ValueError((policy, cost))
    graph = SparseGraph(pairs, b, n)
    total = graph.original.sum(-1).clamp_min(1)
    unit = cost == "unit"
    weight = None if unit else graph.original / graph.original.amax(-1, keepdim=True).clamp_min(1)
    price = (graph.original / total.unsqueeze(-1)).mean(1)
    info = torch.zeros(b, 4, device=pairs.device)
    info[:, 3] = 1/(n*n)
    original_id = torch.arange(n, device=pairs.device)
    def play():
        active = graph.rank > 1
        if policy == "md":
            scores = model.score(graph.deg, info, weight, graph.aggregate)
        elif policy == "hda":
            scores = graph.deg.amax(1)
        else:
            scores = torch.rand((b, graph.n), device=pairs.device, generator=generator)
            scores.masked_fill_(graph.deg[:, 0] == 0, -torch.inf)
        action = scores.argmax(-1)
        value = active / n if unit else price.gather(1, action[:, None])[:, 0]*active
        info[:, 0] += active / n
        picked = graph.deg.gather(2, action[:, None, None].expand(b, 2, 1)).squeeze(2)
        info[:, 1:3] += picked * (2 / total) * active[:, None]
        graph.remove(action, active)
        selected = original_id.gather(0, action).masked_fill(~active, -1)
        return torch.stack((selected.float(), value, graph.rank.float()))

    initial = graph.rank.clone()
    records = []
    # Warm up outside capture. Reuse the same buffers for the next action.
    # A custom random generator requires explicit registration, so use eager for that case.
    use_graph = capture and (policy != "random" or generator is None)
    replay = None
    previous_stream = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(previous_stream)
        warmup = 3
        for t in range(n):
            if t % 16 == 0 and not (graph.rank > 1).any().item():
                break
            # For a single large graph, compact the surviving non-isolated
            # nodes periodically. Keep original prices and original vertex IDs.
            if b == 1 and n >= 2048 and (t == 0 or t % 512 == 0):
                replay = None
                warmup = t + 3
                ids = (graph.deg[0, 0] > 0).nonzero().flatten()
                mapping = torch.full((graph.n,), -1, device=pairs.device, dtype=torch.long)
                mapping[ids] = torch.arange(len(ids), device=pairs.device)
                layer, u, v = graph.pairs.long()
                keep = (graph.group[0, u] == graph.group[0, v]) & (mapping[u] >= 0) & (mapping[v] >= 0)
                packed = torch.stack((layer[keep], mapping[u[keep]], mapping[v[keep]]))
                original_id = original_id[ids]
                price = price[:, ids]
                if not unit:
                    weight = weight[:, :, ids]
                graph = SparseGraph(packed, 1, len(ids))
            if not use_graph or t < warmup:
                records.append(play())
            else:
                if replay is None:
                    replay = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(replay, stream=stream):
                        record = play()
                replay.replay()
                records.append(record.clone())
        stream.synchronize()
    seq = torch.stack(records) if records else torch.empty(0, 3, b, device=pairs.device)
    actions, costs = seq[:, 0].long(), seq[:, 1]
    ranks = torch.cat((initial[None], seq[:, 2].int()))
    return measures(ranks, costs), dict(ranks=ranks, actions=actions, costs=costs)
