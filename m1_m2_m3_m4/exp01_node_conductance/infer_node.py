"""Run a saved actor without loading the critic into a model."""
import argparse
from pathlib import Path
import torch
from node_policy import NodeActor, CriticSignals, node_conductance, read


def load_actor(checkpoint,device='cuda'):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    net=NodeActor(state['config']['dim'])
    net.load_state_dict(state['model'],strict=True)
    return net.to(device).eval()


@torch.no_grad()
def select(actor,env):
    """Return node indices, with -1 for completed graphs."""
    logits=actor(env.edges,env.info(),node_conductance(env.current))
    return logits.argmax(1).masked_fill(env.f<=0,-1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path,nargs='?',default=Path('runs/main/node/2026/best.pt'))
    args=p.parse_args()
    env=CriticSignals(*(x[:8] for x in read('val_uv')))
    model=load_actor(args.checkpoint)
    area=torch.zeros_like(env.f)
    for step in range(env.edges.size(-1)):
        if not (env.f>0).any():
            break
        action=select(model,env)
        if step==0:
            print('First actions:',action.tolist())
        area-=env.step(action.clamp_min(0))
    assert (env.f==0).all() and torch.isfinite(area).all()
    print('Mean RCF of the first 8 validation graphs:',float(area.mean()))
