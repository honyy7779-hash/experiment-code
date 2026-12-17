"""Replay the first logged batch and verify which state quantity was used."""
from core import *
from electric import Function

@torch.no_grad()
def verify(g):
    uv=g[1]=='1'
    functional=g[2]=='1'
    with (HERE/'results'/g/'rewards.npyseq').open('rb') as f:
        t,i,r,ret,act=np.load(f)
    t=t.astype(int)
    i=i.astype(int)
    h=np.full((t.max()+1,500),-1,dtype=np.int64)
    h[t,i]=act.astype(int)
    h=torch.from_numpy(h).cuda()
    a,v,w=[x[:500] for x in read('train_'+('uv' if uv else 'gmm'))]
    env=Env(a,v,uv)
    f=Function(env.edges,w)
    expected=[]
    pooled=[]
    for move in h:
        active=env.rank>1
        assert torch.equal(active,move>=0)
        cost=env.advance(move.clamp_min(0),active)
        old=f(env.edges)
        target=f.pair_last if functional else env.rank/env.initial
        expected.append(-cost*target)
        pooled.append(-cost*old)
    assert (env.rank<=1).all()
    error=float(abs(torch.stack(expected).cpu().numpy()[t,i]-r).max())
    delta=float(abs(torch.stack(pooled).cpu().numpy()[t,i]-r).mean())
    assert error<1e-7 and delta>1e-7
    return dict(records=len(r),max_abs_error=error,mean_abs_difference_from_pooled=delta)
if __name__=='__main__':
    data={g:verify(g) for g in ['E00','E10','E01','E11']}
    print(data)
    (HERE/'audit/reward_replay.json').write_text(json.dumps(data,indent=2))
