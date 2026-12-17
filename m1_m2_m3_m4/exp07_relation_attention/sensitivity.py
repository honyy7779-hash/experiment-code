"""Resample each trained mismatch policy, with no model selection."""
from policy import SEEDS, SHUFFLE, HERE, evaluate, load_actor, read
from diagnostics import DRAWS, write
import torch
import numpy as np

@torch.no_grad()
def run(root):
    torch.backends.cuda.matmul.allow_tf32=False
    graphs=read('val_uv')
    rows=[]
    for group in SHUFFLE:
        for seed in SEEDS:
            actor,_=load_actor(root,group,seed)
            for draw in DRAWS:
                rcf=evaluate(actor,graphs,draw)[:,0]
                rows.append(dict(group=group,seed=seed,draw=draw,graphs=len(rcf),rcf=rcf.mean()))
            vals=[row['rcf'] for row in rows[-3:]]
            print(group,seed,'mean',np.mean(vals),'range',np.ptp(vals),flush=True)
    write(root/'sensitivity.csv',rows)

if __name__=='__main__':
    run(HERE/'runs/main')
