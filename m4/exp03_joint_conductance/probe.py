"""Frozen policy, 512 validation graphs only. No updating or checkpoint selection."""
import csv
import json

from run import (DIM, ROOT, ElectricNet, Env, Signals, MultiDismantler,
                 evaluate, read, torch)


@torch.no_grad()
def probe(group):
    folder = ROOT/group
    step = json.loads((folder/'selection.json').read_text())['best']
    state = torch.load(folder/f'{step}.pt', map_location='cpu', weights_only=True)
    electric = ElectricNet(DIM).cuda().eval()
    degree = MultiDismantler(DIM).cuda().eval()
    for net in [electric, degree]:
        net.load_state_dict(state)
    data = read('val_uv')
    a, v, w = data
    env = Env(a, v, True)
    observed = Signals(env, w)
    unit = Signals(env, torch.ones_like(w))
    original = electric(env.edges, observed.info(env, True))
    unweighted = electric(env.edges, unit.info(env, True))
    off = degree(env.edges, env.info())
    mask = env.edges[:, 0].any(-1)
    for z in [original, unweighted, off]:
        assert torch.equal(torch.isfinite(z), mask)
    def changed(other):
        return int((original.argmax(1)!=other.argmax(1)).sum())
    # Both rollouts use the real weights for all metrics, including with the feature off.
    on_values = evaluate(electric, data).mean(0)
    off_values = evaluate(degree, data).mean(0)
    ref = min(json.loads((folder/'val.json').read_text()), key=lambda r:r['joint'])
    assert abs(on_values[2]-ref['joint']) < 1e-6
    return [group, step, len(a), changed(unweighted), changed(off),
            float((original[mask]-unweighted[mask]).abs().mean()),
            *on_values[:3], *off_values[:3]]


if __name__ == '__main__':
    import sys
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [probe(group) for group in (sys.argv[1:] or
                   ['electric_J','electric_S','electric_F','electric_S75','electric_S25'])]
    with (ROOT/'probe.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['group','step','n','changed_unit_control','changed_degree_only',
                         'mean_abs_q_change_unit','on_structure','on_rcf','on_joint',
                         'off_structure','off_rcf','off_joint'])
        writer.writerows(results)
    for row in results:
        print(row)
