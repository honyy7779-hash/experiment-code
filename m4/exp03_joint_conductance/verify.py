"""Independent reference for the pooled metric and actual replay transitions."""
import numpy as np
import torch
from run import (DIM, ElectricNet, Env, StateReplay, Signals, collect,
                 evaluate, read, reward, GROUPS, ROOT)
from check import ref  # componentwise grounded Laplacian on CPU


def reference(env, w):
    a = env.edges.double()
    a[:, 0] *= w
    return np.array([[ref(layer) for layer in graph] for graph in a.cpu().numpy()])


def pooled(c, means):
    x, y = (c / means[:, :, None, None]).transpose(1, 0, 2, 3)
    h = np.divide(2*x*y, x+y, out=np.zeros_like(x), where=x+y>0)
    return np.triu(h, 1).sum((1, 2))


@torch.no_grad()
def check():
    torch.manual_seed(137)
    device = 'cuda'
    a = torch.zeros(2, 2, 4, 4, dtype=torch.bool, device=device)
    a[:, :, 0, 1] = a[:, :, 1, 0] = a[:, :, 2, 3] = a[:, :, 3, 2] = True
    w = a[:, 0].double()
    w[:, 0, 1] = w[:, 1, 0] = 9.
    env = Env(a, torch.ones(2, 4, device=device, dtype=torch.bool), True)
    sig = Signals(env, w)
    net = ElectricNet(DIM).cuda().eval()
    q = net(env.edges, sig.info(env, True))
    assert (q[0, 0]-q[0, 2]).abs() > 1e-7
    _, values = sig.step(env, torch.tensor([0, 2], device=device))
    np.testing.assert_allclose(values.cpu(), [7/34, 27/34], atol=1e-12)
    print('unequal components, retained totals', values.tolist(), 'initial Q gap', float(q[0, 0]-q[0, 2]))

    a, v, w = data = tuple(x[:32] for x in read('val_uv'))
    env = Env(a, v, True)
    sig = Signals(env, w)
    c0 = reference(env, w)
    means = c0.sum((2, 3)) / (c0>0).sum((2, 3))
    peak = c0.sum(-1).max(-1, keepdims=True)
    base = pooled(c0, means)
    metrics = np.zeros((len(v), 4))
    n0 = env.alive.sum(1).cpu().numpy()
    n = v.sum(1).cpu().numpy()
    f = np.ones(len(v))
    errors = []
    returns = {alpha:np.zeros(len(v)) for alpha in sorted(set(GROUPS.values()))}
    for t in range(a.size(-1)):
        if not (f > 0).any():
            break
        prev = env.rank.cpu().numpy()
        info = sig.info(env, True)
        action = net(env.edges, info).argmax(1)
        s1, f1 = sig.step(env, action)
        c = reference(env, w)
        f = pooled(c, means) / base
        s = (prev>1) * env.rank.cpu().numpy() / env.initial.cpu().numpy()
        errors.append([np.max(abs(f1.cpu().numpy()-f)), np.max(abs(sig.features.cpu().numpy()-c.sum(-1)/peak))])
        metrics += np.stack([s/n0, f/n0, .5*(s+f)/n0, s/n], 1)
        for alpha in returns:
            returns[alpha] -= reward(s1, f1, sig.n0, alpha).cpu().numpy()
    assert not f.any()
    e = np.max(errors, 0)
    assert e[0] < 1e-10 and e[1] < 1e-6
    calc = evaluate(net, data)
    np.testing.assert_allclose(metrics, calc, atol=1e-10)
    for alpha, total in returns.items():
        np.testing.assert_allclose(total, alpha*metrics[:, 0]+(1-alpha)*metrics[:, 1], atol=2e-8, rtol=0)
    print('32 full trajectories, max abs error F, node rows', e.tolist(),
          'max abs area error', abs(calc-metrics).max(), 'alphas', list(returns))

    # Replay a single graph to check all current/next features and five-step returns.
    sample = tuple(x[:1] for x in data)
    replay = StateReplay(True, capacity=100)
    length = collect(net, sample, .5, 0., replay)
    batch = replay.data
    env = Env(a[:1], v[:1], True)
    sig = Signals(env, w[:1])
    states, features, gains = [env.edges], [sig.info(env, True)], []
    for j in range(length):
        s, f = sig.step(env, batch['action'][j:j+1])
        gains.append(-.5*(float(s)+float(f))/int(n0[0]))
        states.append(env.edges)
        features.append(sig.info(env, True))
    assert sig.f.item() == 0 and length > 5
    for j in range(length):
        end = min(j+5, length)
        assert bool(batch['done'][j]) == (end == length)
        assert torch.equal(batch['edges'][j], states[j][0])
        assert torch.equal(batch['future'][j], states[end][0])
        torch.testing.assert_close(batch['info'][j], features[j][0])
        torch.testing.assert_close(batch['next_info'][j], features[end][0])
        assert abs(float(batch['reward'][j])-sum(gains[j:end])) < 1e-7
    print('verified replay transitions including terminal tail', length)


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        check()
