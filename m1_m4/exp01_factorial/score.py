"""All policies use the same test environment determined only by the graph family."""
from core import *
from electric import Function
import csv

@torch.no_grad()
def evaluate(net,key,save_to):
    a,v,w=read(key)
    uv=not key.endswith('gmm')
    b,_,n,_=a.shape
    env=Env(a,v,uv)
    f=Function(env.edges,w)
    assert (f.start>0).all()
    initial=env.alive.sum(1).double() if uv else v.sum(1).double()
    rank=[env.rank]
    live=[env.alive.sum(1)]
    functional=[f.last]
    equal=[f.pair_last]
    actions,prices,valid=[],[],[]
    timers=[]
    for t in range(n):
        # Keep the baseline training horizon. At inference continue only for
        # auxiliary functional measurement, stopping at the last reachable pair.
        active=f.last>0
        if t%8==0 and not active.any().item():break
        assert env.edges.dtype==torch.bool
        evt=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        timers.append(evt)
        evt[0].record()
        act=net(env.edges,env.info(),None).argmax(1)
        evt[1].record()
        valid.append(~active|env.edges[:,0].any(-1).gather(1,act[:,None])[:,0])
        actions.append(act.masked_fill(~active,-1))
        structural=env.rank>1
        prices.append(env.advance(act,active)*structural)
        rank.append(env.rank)
        live.append(env.alive.sum(1))
        evt[2].record()
        functional.append(f(env.edges))
        equal.append(f.pair_last)
        evt[3].record()
    r,c,z,h,s=map(torch.stack,[rank,prices,functional,actions,live])
    assert torch.stack(valid).all() and torch.isfinite(z).all() and not z[-1].any()
    assert (r[-1]<=1).all() and (r[1:]<=r[:-1]).all()
    ordered=h.sort(0).values
    assert ((ordered[1:]!=ordered[:-1])|(ordered[1:]<0)).all()
    assert torch.equal(h>=0,z[:-1]>0)
    q=torch.stack(equal)
    assert torch.isfinite(q).all() and torch.equal(q>0,z>0) and (q[0]==1).all()
    score=measures(r,c)
    metrics=torch.stack([z[1:].sum(0)/initial,score[:,0],score[:,1],(z[:-1]>.1).sum(0)/initial,
                         (h>=0).sum(0).double(),(r[:-1]>1).sum(0).double(),
                         (z[1:]*(r[:-1]>1)).sum(0)/initial,
                         (s[0]-s[-1]-(h>=0).sum(0)).double(),initial,q[1:].sum(0)/initial],1)
    assert torch.isfinite(metrics).all()
    torch.cuda.synchronize()
    timing=np.asarray([[a.elapsed_time(b),b.elapsed_time(c),c.elapsed_time(d)] for a,b,c,d in timers])
    np.savez_compressed(save_to,batch_ms=timing,F_pair=q.cpu().numpy(),initial_pairs=(f.pairs//2).cpu().numpy(),actions=h.cpu().numpy(),LMCC=r.cpu().numpy(),F=z.cpu().numpy(),
                        live=s.cpu().numpy(),costs=c.cpu().numpy(),metrics=metrics.cpu().numpy())
    return metrics.cpu().numpy()

def main(exp,folder):
    net=net_init().eval()
    src=BASE/'runs/main/unit' if exp=='original' else folder
    for label in ['best','last']:
        ck=torch.load(src/(label+'.pt'),map_location='cpu',weights_only=True)
        net.load_state_dict(ck['model'],strict=True)
        print(label,ck['metrics']['update'],flush=True)
        output=folder/label
        output.mkdir(exist_ok=True)
        rows=[]
        with (output/'metrics.csv').open('w') as fp:
            writer=csv.writer(fp)
            writer.writerow(['id','family','N','RCF','AUDC','Cstar','Cf01','actions','structural_actions','RCF_prefix','cascade','N0','RCF_pair'])
            for family in ['er','ba','gmm']:
                results=[]
                for n in [30,40,50,100,200]:
                    key=f'test_{n}_{family}'
                    values=evaluate(net,key,output/(key+'.npz'))
                    for j,row in enumerate(values):
                        writer.writerow([key+'_'+str(j),family,n,*row])
                    results.append(values)
                    fp.flush()
                summary=np.concatenate(results).mean(0)
                print(label,family,summary[:4],flush=True)
                rows.append(summary.tolist())
        (output/'means.json').write_text(json.dumps(dict(zip(['er','ba','gmm'],rows)),indent=2))

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    main(sys.argv[1],Path(sys.argv[2]))
