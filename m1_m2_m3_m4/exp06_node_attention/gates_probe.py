"""Freeze policy weights. Replace real-node gates only, preserving virtual fusion."""
import argparse
from pathlib import Path
import torch
from policy import GROUPS, SEEDS, NodeAttention, load_actor, read, Communication, evaluate
from diagnostics import write


class FixedGate(NodeAttention):
    def gate(self, h):
        if self.mode == 'half':
            return torch.full_like(h[...,:1],.5)
        return super().gate(h)


@torch.no_grad()
def run(root,groups):
    torch.backends.cuda.matmul.allow_tf32=False
    graphs=read('val_uv')
    rows=[]
    for group in groups:
        for seed in SEEDS:
            fitted,_=load_actor(root,group,seed)
            # Run the two interventions through exactly the same tensor shapes,
            # including N0 which normally dispatches to the original score.
            actor=FixedGate(group).cuda().eval()
            actor.load_state_dict(fitted.state_dict())
            actor.trace={}
            env=Communication(*graphs)
            num=changed=first=0
            diff=0.
            base=torch.zeros_like(env.f)
            for t in range(env.edges.size(-1)):
                valid=env.f>0
                if not valid.any():
                    break
                actor.mode='normal'
                logits=actor(env.edges,env.info())
                actor.mode='half'
                half=actor(env.edges,env.info())
                a=logits.argmax(1)
                delta=(a!=half.argmax(1))&valid
                changed+=int(delta.sum())
                num+=int(valid.sum())
                diff+=float(((logits-half).abs().masked_fill(~env.alive,0).sum(1)/
                             env.alive.sum(1).clamp_min(1))[valid].sum())
                if not t:
                    first=changed
                base-=env.step(a)
            assert (env.f==0).all()
            actor.mode='half'
            altered=evaluate(actor,graphs)[:,0].mean()
            rows.append(dict(group=group,seed=seed,first=first,changed=changed,decisions=num,
                             mean_abs_delta=diff/num,rcf=float(base.mean()),half_rcf=altered,
                             increase_pct=100*(altered/float(base.mean())-1)))
    write(root/'fixed_gate.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    a=p.parse_args()
    run(a.root,a.groups)
