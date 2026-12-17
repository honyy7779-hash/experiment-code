"""Check all three functional rewards and the paired validation graph identities."""
from run import *
@torch.no_grad()
def check():
    torch.backends.cuda.matmul.allow_tf32=False
    a,v,w=(x[:64] for x in read('val_uv'))
    env=Env(a,v,True)
    fn=Signals(env.edges,w)
    legacy=Function(env.edges,w)
    c0=conductance(env.edges,w.double())
    x,y=(c0/legacy.mean).unbind(1)
    expected=fn.values(c0)
    assert (expected-1).abs().max()<1e-10
    errors=[]
    for t in range(12):
        rand=torch.rand_like(v,dtype=torch.float).masked_fill(~env.edges[:,0].any(-1),-torch.inf)
        env.advance(rand.argmax(1),env.rank>1)
        old=legacy(env.edges)
        c=conductance(env.edges,w.double())
        z=fn.values(c)
        aa,bb=(c/fn.ref_layer).unbind(1)
        ratio=(aa*bb*(x+y)/(aa*x+bb*y).clamp_min(1e-30)).masked_fill(~fn.valid,0.)
        alt=torch.where((aa>0)&(bb>0)&fn.valid,2/(aa.reciprocal()+bb.reciprocal()),0.)
        refs=torch.stack([old,legacy.pair_last,alt.sum((1,2))/fn.count],1)
        errors.extend([(refs-z).abs().max().item(),(legacy.pair_last-ratio.sum((1,2))/fn.count).abs().max().item()])
        for i,m in enumerate(METRICS[:3]):
            errors.append((fn.train_signal(env.edges,m)-z[:,i]).abs().max().item())
    assert max(errors)<1e-10
    print('64 graphs, 12 steps, max absolute error',max(errors))
    torch.backends.cuda.matmul.allow_tf32=True
    net=MultiDismantler(D).cuda()
    folder=ROOT/'pair'
    step=json.loads((folder/'val.json').read_text())[-1]
    net.load_state_dict(torch.load(folder/f"{step['step']}.pt",map_location='cpu',weights_only=True))
    v=evaluate(net,read('val_uv')).mean(0)
    err=np.max(np.abs(v-np.array([step[m] for m in METRICS])))
    print('Validation replay',step['step'],'error',err)
    assert err<1e-6
if __name__=='__main__':
    torch.manual_seed(SEED)
    check()
