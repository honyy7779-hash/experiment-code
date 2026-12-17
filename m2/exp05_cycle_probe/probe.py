"""Exact first-action values on six-device duplex cycles. CPU, no retraining."""
from copy import deepcopy
import csv
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
PREV = HERE.parents[1] / 'm1_m2_m3_m4/exp04_partner_matching'
sys.path.insert(0, str(PREV))
from partner_policy import SEEDS, PartnerEnv, MatchingActor
from path_policy import PathActor, PathEnv
from benchmark_partner import directory

def first(env, i):
    child = deepcopy(env)
    cost = -child.step(torch.tensor([i])).item()
    rest = 0.
    if child.f.item() > 0:
        rest = min(first(child, j)[1] for j in range(6) if child.alive[0, j])
    return child.f.item(), cost + rest

@torch.no_grad()
def run():
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['data_ring','group','seed','node','F_after','optimal_rcf_given_first','logit','top_tied_1e-6'])
    for order in ['012435','013524','021435','013245']:
        w = torch.zeros(1, 2, 6, 6, dtype=torch.float64)
        for layer, seq in enumerate(['012345',order]):
            for i,j in zip(seq,seq[1:]+seq[:1]):
                w[0,layer,int(i),int(j)] = w[0,layer,int(j),int(i)] = (.7, 1.)[layer]
        graphs = (w > 0, torch.ones(1,6,dtype=torch.bool), w[:,0])
        env = PathEnv(graphs, 'local')
        exact = [first(env,i) for i in range(6)]
        assert max(v for _,v in exact) - min(v for _,v in exact) > 1e-5
        for group in ['local','structure','sample']:
            for seed in SEEDS:
                state = env if group == 'local' else PartnerEnv(graphs, group)
                net = PathActor() if group == 'local' else MatchingActor(group)
                path = directory(PREV/'runs/main',group,seed)/'best.pt'
                net.load_state_dict(torch.load(path, map_location='cpu',weights_only=True)['model'])
                logits = net.eval()(state.edges,state.info(),state.observation())[0]
                if group == 'local':
                    assert float(logits.max()-logits.min()) < 1e-6
                for i,(f,v) in enumerate(exact):
                    writer.writerow([order,group,seed,i,f,v,float(logits[i]),int(logits.max()-logits[i]<=1e-6)])

if __name__ == '__main__':
    run()
