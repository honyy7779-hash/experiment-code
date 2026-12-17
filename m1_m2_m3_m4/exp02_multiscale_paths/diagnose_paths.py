"""Check the three-way decomposition and relay information on initial validation graphs."""
import argparse
import csv
from pathlib import Path

import torch

from path_policy import PathEnv, direct_weights, read


@torch.no_grad()
def run(root):
    env = PathEnv(read('val_uv'))
    w = direct_weights(env.edges, env.weights)
    two, relay = env.wedges.local(w)
    b = w + two
    c = env.current
    residual = c - b
    print('Maximum B-C:', float((-residual).max()))
    assert residual.min() >= -1.e-9
    torch.testing.assert_close(two[:,1], .5*(w[:,1]@w[:,1]).triu(1).add(
        (w[:,1]@w[:,1]).tril(-1)))
    # Sum of relay shares equals the summed two-hop share over unordered pairs.
    torch.testing.assert_close(relay.sum(-1), (two/b.clamp_min(1e-30)).triu(1).sum((-1,-2)))
    degrees = (w > 0).sum(-1)
    tied = ((degrees.unsqueeze(-1) == degrees.unsqueeze(-2)) & (degrees.unsqueeze(-1)>0)).triu(1)
    separated = tied & ((relay.unsqueeze(-1)-relay.unsqueeze(-2)).abs() > 1e-6)
    total = c.sum((-1,-2))
    fields = {
        'direct_fraction': w.sum((-1,-2))/total,
        'two_hop_fraction': two.sum((-1,-2))/total,
        'residual_fraction': residual.sum((-1,-2))/total,
        'beyond_two_hops_fraction': c.masked_fill(b>0,0).sum((-1,-2))/total,
        'same_degree_pairs': tied.sum((-1,-2)),
        'different_relay_pairs': separated.sum((-1,-2))}
    values = torch.stack(list(fields.values()),-1).cpu().numpy()
    with (root/'structure.csv').open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['id','layer',*fields])
        for layer,name in enumerate(('control','data')):
            rows = values[:,layer]
            for i,r in enumerate(rows):
                writer.writerow([f'val_uv_{i}',name,*r])
            print(name, 'average fractions:', rows[:,:4].mean(0),
                  'same-degree pairs separated:', rows[:,5].sum()/rows[:,4].sum())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('runs/main'))
    run(p.parse_args().root)
