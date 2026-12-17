"""Frozen best policies on the 12-node counterexample with training normalization."""
import argparse
from pathlib import Path

import torch

from partner_policy import GROUPS, SEEDS, PartnerEnv, MatchingActor
from path_policy import PathActor, PathEnv
from benchmark_partner import directory, PRIOR
from diagnose_partner import ring, examples
from analyze_paths import write


@torch.no_grad()
def measure(root):
    torch.set_num_threads(1)
    w = torch.from_numpy(ring()).unsqueeze(0)
    graphs = (w>0, torch.ones(1,12,dtype=torch.bool), w[:,0])
    short = torch.tensor([bool(r['distance']==3) for r in examples()[:12]])
    rows = []
    for g in (*PRIOR,*GROUPS):
        env = PathEnv(graphs,g) if g in PRIOR else PartnerEnv(graphs,g)
        for s in SEEDS:
            actor = PathActor() if g in PRIOR else MatchingActor(g)
            ck = torch.load(directory(root,g,s)/'best.pt',map_location='cpu',weights_only=True)
            actor.load_state_dict(ck['model'])
            z = actor.eval()(env.edges,env.info(),env.observation())[0].double()
            delta = (z[short].mean()-z[~short].mean()).item()
            within = max((v.max()-v.min()).item() for v in (z[short],z[~short]))
            assert within < 1e-5
            if g in (*PRIOR,'reach','structure'):
                assert abs(delta)<1e-5
            rows.append(dict(group=g,seed=s,logit_3=z[short].mean().item(),
                             logit_6=z[~short].mean().item(),difference=delta,
                             within_spread=within))
    write(root/'ring_logits.csv', rows)
    for g in (*PRIOR,*GROUPS):
        print(g, [round(r['difference'],7) for r in rows if r['group']==g])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    measure(p.parse_args().root)
