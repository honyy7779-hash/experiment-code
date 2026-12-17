from core import *
from electric import Function
from check import ref
torch.set_num_threads(1)
torch.manual_seed(2026)
for uv in [True,False]:
    a,v,w=[z[:64] for z in read('val_'+('uv' if uv else 'gmm'))]
    env=Env(a,v,uv)
    fun=Function(env.edges,w)
    def cpu():
        g=env.edges.double()
        g[:,0]*=w
        return np.array([[ref(layer) for layer in graph] for graph in g.cpu().numpy()])
    c=cpu()
    mean=c.sum((2,3))/(c>0).sum((2,3))
    def fused(c):
        x,y=(c/mean[:,:,None,None]).transpose(1,0,2,3)
        return np.divide(2*x*y,x+y,out=np.zeros_like(x),where=x+y>0)
    start=fused(c)
    ok=np.triu(start>0,1)
    err=0.
    assert (fun.reward_signal(env.edges)-1).abs().max()<1e-9
    for j in range(8):
        act=torch.rand(v.shape,device='cuda').masked_fill(~env.edges[:,0].any(-1),-torch.inf).argmax(1)
        env.advance(act,env.rank>1)
        pred=fun.reward_signal(env.edges).cpu().numpy()
        h=fused(cpu())
        expected=(np.divide(h,start,where=ok,out=np.zeros_like(start))).sum((1,2))/ok.sum((1,2))
        err=max(err,np.max(np.abs(pred-expected)))
        assert np.isfinite(pred).all() and err<1e-9
    print('uv',uv,'states',len(v)*8,'max_abs_error',err,flush=True)
# Two disjoint components with conductances 9 and 1. Removing either pair
# should retain exactly half the initial pair-normalized performance.
a=torch.zeros((2,2,4,4),device='cuda',dtype=torch.bool)
a[:,:,0,1]=a[:,:,1,0]=a[:,:,2,3]=a[:,:,3,2]=True
w=a[:,0].double()
w[:,0,1]=w[:,1,0]=9.
f=Function(a,w)
a[0,:,:2,:2]=False
a[1,:,2:,2:]=False
print('pooled',f(a).tolist(),'pair',f.pair_last.tolist())
assert torch.allclose(f.pair_last,torch.full_like(f.pair_last,.5))
