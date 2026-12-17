"""Evaluate alternate definitions on the same synthetic validation trajectories, without fitting."""
from check_objective import *
@torch.no_grad()
def evaluate():
    torch.backends.cuda.matmul.allow_tf32=True
    a,v,w=read('val_uv')
    env=Env(a,v,True)
    n0=env.alive.sum(1).double()
    initial=conductance(env.edges,w.double())
    valid=(initial>0).all(1)
    reference=initial.masked_fill(~valid[:,None],1)
    count=valid.sum((1,2))
    def mean_pair(z):
        return (z*valid).sum((1,2))/count
    net=net_init().eval()
    with (out/'validation_retention.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['group','step','family','pair_area','layer_first_area','reachable_pair_area','quality_loss_area'])
        for group,ck in [('E10','best'),('E11','best'),('E11','last')]:
            state=torch.load(HERE/f'results/{group}/{ck}.pt',map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'])
            env=Env(a,v,True)
            fun=Function(env.edges,w)
            joint=fun.fuse(initial).masked_fill(~valid,1)
            totals=torch.zeros(len(a),4,device='cuda',dtype=torch.double)
            active=valid.any((1,2))
            for t in range(a.shape[-1]):
                if t%8==0 and not active.any().item():break
                act=net(env.edges,env.info(),None).argmax(1)
                env.advance(act,active)
                c=conductance(env.edges,w.double())
                x,y=(c/reference).unbind(1)
                alt=mean_pair(2*x*y/(x+y).clamp_min(1e-30))
                old=mean_pair(fun.fuse(c)/joint)
                reachable=mean_pair((c>0).all(1).double())
                assert (old<=reachable+1e-8).all() and (alt<=reachable+1e-8).all()
                totals+=torch.stack([old,alt,reachable,reachable-old],1)/n0[:,None]
                active=reachable>0
            assert not active.any()
            for fam,part in [('all',totals),('er',totals[::2]),('ba',totals[1::2])]:
                row=[group,state['metrics']['update'],fam,*part.mean(0).tolist()]
                writer.writerow(row)
                print(row)
if __name__=='__main__':evaluate()
