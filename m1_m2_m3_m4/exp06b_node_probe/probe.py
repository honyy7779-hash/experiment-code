"""Frozen real-node interventions, exp06 validation set only."""
from pathlib import Path
import sys, csv, argparse
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "exp06_node_attention"
sys.path.insert(0,str(EXP))
from policy import NodeAttention, SEEDS, load_actor, read, evaluate

class Probe(NodeAttention):
    def mix(self, h, step):
        self.step = step
        return super().mix(h, step)

    def gate(self,h):
        g = super().gate(h)
        if self.step < 3:
            return g * self.early[self.step-1]
        if self.forced is not None:
            return self.forced.expand_as(g)
        return g

@torch.no_grad()
def run(out):
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = read('val_uv')
    assert len(graphs[0]) == 512
    out.mkdir(exist_ok=True,parents=True)
    rows, scores = [], {}
    for budget,group in [(2500,'N0'),(5000,'N0'),(2500,'N3'),(2500,'N4')]:
        root = EXP/'runs/main'
        if budget == 5000:
            root = root/'extended'
        modes = {'base':None,'off':(0,0),'half':(.5,.5),'weak':(.25,.25),'strong':(.75,.75),
                 'equal':(1,1),'data_to_control':(.5,0),'control_to_data':(0,.5),
                 'favor_data':(.75,.25),'favor_control':(.25,.75)} if group=='N0' else {
                 'base':(1,1),'no_first':(0,1),'no_second':(1,0),'no_early':(0,0),'weak_early':(.2,.2)}
        for seed in SEEDS:
            fitted, step = load_actor(root,group,seed)
            actor = Probe(group).cuda().eval()
            actor.load_state_dict(fitted.state_dict())
            actor.trace = {}
            for name,setting in modes.items():
                actor.forced = None
                actor.early = (1,1)
                if group=='N0' and setting is not None:
                    actor.forced = torch.tensor(setting,device='cuda',dtype=torch.float32).view(1,2,1,1)
                elif group!='N0':
                    actor.early=setting
                v = evaluate(actor,graphs)[:,0]
                assert np.isfinite(v).all()
                if name=='base':
                    base = v
                    np.testing.assert_allclose(base,evaluate(fitted,graphs)[:,0],atol=1e-8,rtol=0)
                scores[f'{budget}_{group}_{seed}_{name}']=v
                rows.append(dict(budget=budget,model=group,seed=seed,selected=step,mode=name,
                                 rcf=v.mean(),reduction_pct=100*(1-v.mean()/base.mean())))
        for mode in modes:
            z=[r for r in rows if r['budget']==budget and r['model']==group and r['mode']==mode]
            mean=np.mean([r['rcf'] for r in z])
            if mode=='base': ref=mean
            print(budget,group,mode,round(mean,8),round(100*(1-mean/ref),5),[round(r['reduction_pct'],4) for r in z],flush=True)
    with (out/'probe.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/'scores.npz',**scores)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    run(p.parse_args().output)
