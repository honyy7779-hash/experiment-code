"""Frozen R0h diagnostics on the validation pool. No updates or checkpoint selection."""
from pathlib import Path
import csv,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from policy import RelationActor,load_actor,read,evaluate,SEEDS

class Probe(RelationActor):
    def messages(self,a,h,p):
        if self.setting=='original':
            return super().messages(a,h,p)
        direct=(a==1).float()
        weights=direct if self.setting in ('one','mass_only') else a
        scale=a if self.setting=='mass_only' else direct
        x=self.sender(h).tanh()
        pooled=(weights@x)/weights.sum(-1,keepdim=True).clamp_min(1)
        d=scale.sum(-1,keepdim=True)
        msg=d*self.pair(pooled,pooled.flip(1),(d.flip(1)>0).float())
        gate=self.receiver(torch.cat((h,h.flip(1)),-1)).sigmoid()
        return self.out(gate*msg)

@torch.no_grad()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    graphs=read('val_uv')
    out=Path(sys.argv[1])
    with out.open('x',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['budget','seed','best_step','setting','graph','rcf'])
        for budget in [2500,5000]:
            root=ROOT/'runs/main'
            if budget==5000: root=root/'extended'
            for seed in SEEDS:
                model,step=load_actor(root,'R0h',seed)
                actor=Probe('R0h').cuda().eval()
                actor.load_state_dict(model.state_dict())
                for mode in ['original','mass_only','mean_only','one']:
                    actor.setting=mode
                    vals=evaluate(actor,graphs)[:,0]
                    assert len(vals)==512 and np.isfinite(vals).all()
                    if mode=='original':
                        np.testing.assert_allclose(vals,evaluate(model,graphs)[:,0],rtol=0,atol=1e-8)
                        base=vals.mean()
                    print(budget,seed,mode,vals.mean(),100*(vals.mean()/base-1),flush=True)
                    writer.writerows((budget,seed,step,mode,i,v) for i,v in enumerate(vals))
if __name__=='__main__':
    run()
