"""Permute the strict two-hop count within each graph, layer and one-hop degree."""
from extent import Probe,ROOT,torch,load_actor,SEEDS,read,evaluate,csv,np,sys,Path

class Swap(Probe):
    def messages(self,a,h,p):
        if self.setting=='original':
            return super().messages(a,h,p)
        deg=(a==1).sum(-1)
        mass=a.sum(-1)
        control=deg.double()+torch.rand(deg.shape,device=deg.device,generator=self.gen)
        order=control.argsort(-1)
        d=deg.gather(-1,order)
        idx=torch.arange(d.size(-1),device=d.device).expand_as(d)
        start=torch.where(d!=d.roll(1,-1),idx,0).cummax(-1).values
        nxt=torch.where((d!=d.roll(-1,-1)) | (idx==d.size(-1)-1),start,idx+1)
        ids=torch.empty_like(order).scatter_(-1,order,order.gather(-1,nxt))
        new=mass.gather(-1,ids)
        assert torch.equal(deg,deg.gather(-1,ids)) and torch.equal(new.sort(-1).values,mass.sort(-1).values)
        if self.setting=='swap_both':
            altered=new
        elif self.setting=='swap_control':
            altered=torch.stack((new[:,0],mass[:,1]),1)
        else:
            altered=torch.stack((mass[:,0],new[:,1]),1)
        if self.first_step:
            self.ratio=float((altered!=mass).sum()/(deg>0).sum())
            self.first_step=False
        x=self.sender(h).tanh()
        pooled=(a@x)/mass.unsqueeze(-1).clamp_min(1)
        msg=altered.unsqueeze(-1)*self.pair(pooled,pooled.flip(1),(mass.flip(1)>0).float().unsqueeze(-1))
        gate=self.receiver(torch.cat((h,h.flip(1)),-1)).sigmoid()
        return self.out(gate*msg)
@torch.no_grad()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    graphs=read('val_uv')
    with Path(sys.argv[1]).open('x',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['seed','rng','mode','changed_initial_share','graph','rcf'])
        for seed in SEEDS:
            model,step=load_actor(ROOT/'runs/main/extended','R0h',seed)
            actor=Swap('R0h').cuda().eval()
            actor.load_state_dict(model.state_dict())
            for mode in ['original','swap_both','swap_control','swap_data']:
                for rng in ([912] if mode=='original' else [912,913,914]):
                    actor.gen=torch.Generator(device='cuda').manual_seed(rng)
                    actor.setting=mode
                    actor.first_step=True
                    actor.ratio=0
                    vals=evaluate(actor,graphs)[:,0]
                    assert len(vals)==512 and np.isfinite(vals).all()
                    if mode=='original': base=vals.mean()
                    print(seed,rng,mode,actor.ratio,100*(vals.mean()/base-1),flush=True)
                    writer.writerows((seed,rng,mode,actor.ratio,i,v) for i,v in enumerate(vals))
if __name__=='__main__':
    run()
