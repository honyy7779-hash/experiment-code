"""Actor-only decisions on stable topology and the original four public fields."""
from pathlib import Path
import argparse
import torch

from policy import GROUPS, SEEDS, load_actor, peel
from development import read_dev


@torch.no_grad()
def predict(actor,edges,info):
    logits=actor(edges,info)
    return logits.argmax(1).masked_fill(~logits.isfinite().any(1),-1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=GROUPS,default='N0')
    p.add_argument('--seed',type=int,choices=SEEDS,default=2026)
    p.add_argument('--root',type=Path,default=Path('runs/main'))
    a=p.parse_args()
    actor,_=load_actor(a.root,a.group,a.seed,device='cpu')
    adj,alive,_=read_dev('er',30,'cpu')
    edges,_=peel(adj[:8],alive[:8])
    info=torch.zeros(8,4)
    info[:,3]=alive[:8].sum(1).float().reciprocal().square()
    print(predict(actor,edges,info).tolist())
