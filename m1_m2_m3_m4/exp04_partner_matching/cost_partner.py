"""One CPU thread, steady-state action latency, batch size one, fixed initial states."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from partner_policy import ROOT, GROUPS, Inputs, MatchingActor
from path_policy import PathActor, Wedges, direct_weights, encode
from analyze_paths import write
from electric import conductance
from functional import peel


@torch.no_grad()
def measure(root):
    torch.manual_seed(555)
    torch.set_num_threads(1)
    rows = []
    for n in (50,100,200):
        graphs = []
        for family in ('er','ba'):
            filename = ROOT/f'm1_m4/exp01_factorial/data/test_{n}_{family}.pt'
            data = torch.load(filename,weights_only=True,map_location='cpu')
            for j in range(10):
                raw,alive,control = (t[j:j+1] for t in data)
                e,_ = peel(raw,alive)
                info = torch.zeros(1,4)
                info[:,3] = alive.sum(1).float().reciprocal().square()
                c = conductance(e,control.double())
                scale = (c.sum((2,3))/(c>0).sum((2,3)).clamp_min(1))[:,:,None,None]
                graphs.append((e,control,info,c,scale))
        for group in ('local','full',*GROUPS):
            actor = (MatchingActor(group) if group in GROUPS else PathActor()).eval()
            elapsed = []
            for e,ctrl,info,c,scale in graphs:
                if group in GROUPS:
                    inputs = Inputs(e,ctrl,group)
                else:
                    index = Wedges(direct_weights(e,ctrl))
                def run():
                    start = perf_counter()
                    needs = group in ('sample','shuffle','all','full')
                    strength = conductance(e,ctrl.double()) if needs else None
                    split = perf_counter()
                    if group in GROUPS:
                        obs = inputs(e,strength/scale if needs else None)
                    else:
                        obs = encode(direct_weights(e,ctrl),strength,index,group)
                    middle = perf_counter()
                    actor(e,info,obs).argmax(1)
                    end = perf_counter()
                    return np.array([split-start if needs else 0,middle-split,end-middle,
                                     end-split,end-start])*1000
                run()
                elapsed.append(np.median([run() for _ in range(5)],axis=0))
            med = np.median(elapsed,axis=0)
            rows.append(dict(group=group,N=n,graphs=len(graphs),solver_ms=med[0],prepare_ms=med[1],
                             forward_ms=med[2],cached_ms=med[3],standalone_ms=med[4]))
    write(root/'cpu_cost.csv',rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    measure(p.parse_args().root)
