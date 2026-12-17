"""Post hoc replay of every R3.1 change and the corresponding identity permutation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from policy import HERE, Communication, SEEDS, read, load_actor, permutation, pack
from diagnostics import write,DRAWS


@torch.no_grad()
def run(trial):
    torch.backends.cuda.matmul.allow_tf32=False
    graphs=read('val_uv')
    rows=[]
    for seed in SEEDS:
        actor,_=load_actor(HERE/'runs/main','R1',seed)
        env=Communication(*graphs)
        gens={s:torch.Generator(device='cuda').manual_seed(s) for s in DRAWS}
        for step in range(50):
            active=env.f>0
            if not active.any():
                break
            e,x=env.edges,env.info()
            actor.mode=None
            score=actor(e,x)
            a=score.argmax(1)
            eligible=e.all(1).sum(-1)>=2
            actor.mode='R3.1'
            for draw,rng in gens.items():
                p=permutation(e,actor.mode,rng)
                alt=torch.where(eligible,actor(e,x,pack(e,p)),score)
                b=alt.argmax(1)
                for i in ((a!=b)&active).nonzero().flatten().tolist():
                    ids=torch.arange(e.size(-1),device=e.device).expand_as(e[:,0])
                    null=torch.where(eligible,actor(e,x,pack(e,ids.int())),score)
                    gap=score[i,a[i]]-score[i,b[i]]
                    rows.append(dict(trial=trial,seed=seed,draw=draw,graph=i,removed=step,original=int(a[i]),
                                     matched=int(b[i]),identity=int(null[i].argmax()),gap=float(gap),
                                     max_delta=float((score[i]-alt[i]).abs()[env.alive[i]].max()),
                                     shared_original=int(e[i,:,a[i]].all(0).sum()),
                                     shared_matched=int(e[i,:,b[i]].all(0).sum())))
            env.step(a)
    assert all(r['gap']<=1e-6 and r['max_delta']<=1e-6 for r in rows)
    print('Replay',trial,len(rows),'raw changes, all within 1e-6')
    return rows

if __name__=='__main__':
    write(HERE/'probes/replay_ties.csv',[r for i in range(5) for r in run(i)])
