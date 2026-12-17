"""Read-only diagnostics for synthetic communication graphs. Reads the archived joint experiment."""
import sys, csv
from pathlib import Path
out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'m1_m4'/'exp01_factorial'))
from core import Env, net_init, read, HERE, torch, np
from electric import Function, conductance

def tails():
    with (out/'trajectory_summary.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['group','checkpoint','family','count','continued_fraction','tail_area','full_pair_area','tail_share','training_equivalent_area','first_10pct_area','remaining_area'])
        for label in ['best','last']:
            for group in ['E10','E11']:
                rows=[]
                for family in ['er','ba']:
                    for n in [30,40,50,100,200]:
                        with np.load(HERE/f'results/{group}/{label}/test_{n}_{family}.npz') as d:
                            rank=d['LMCC'][:-1]
                            q=d['F_pair'][1:]
                            m=d['metrics']
                        n0=m[:,8]
                        early=10*np.arange(1,len(q)+1)[:,None]<=n0
                        assert np.allclose(q.sum(0)/n0,m[:,9])
                        rows.append(np.stack([m[:,4]>m[:,5],(q*(rank<=1)).sum(0)/n0,m[:,9],(q*(rank>1)).sum(0)/n,(q*early).sum(0)/n0,(q*~early).sum(0)/n0],axis=1))
                data=np.concatenate(rows)
                assert len(data)==1600
                for fam,part in [('er',data[:800]),('ba',data[800:]),('all',data)]:
                    frac,tail,full,proxy,early,late=part.mean(0)
                    writer.writerow([group,label,fam,len(part),frac,tail,full,tail/full,proxy,early,late])

@torch.no_grad()
def validation():
    torch.backends.cuda.matmul.allow_tf32=True
    a,v,w=read('val_uv')
    start=Env(a,v,True)
    ref=Function(start.edges,w)
    x,y=(conductance(start.edges,w.double())/ref.mean).unbind(1)
    mask=((x>0)&(y>0)).triu(1)
    share=(y/(x+y))[mask].cpu().numpy()
    print('Initial layer sensitivity (control), pooled validation pairs:',len(share),np.quantile(share,[.05,.5,.95]),'outside [1/3,2/3]',((share<1/3)|(share>2/3)).mean())
    net=net_init().eval()
    with (out/'validation_scores.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['group','update','saved_best','val_RCF','val_RCF_pair'])
        for group in ['E10','E11']:
            src=HERE/'results'/group
            best=torch.load(src/'best.pt',map_location='cpu',weights_only=True)['metrics']['update']
            results=[]
            for p in sorted(src.glob('step_*.pt'))+[src/'best.pt']:
                ck=torch.load(p,map_location='cpu',weights_only=True)
                step=ck['metrics']['update']
                if step==best and p.name!='best.pt': continue
                net.load_state_dict(ck['model'])
                env=Env(a,v,True)
                n0=env.alive.sum(1).double()
                fun=Function(env.edges,w)
                scores=torch.zeros(2,len(a),dtype=torch.double,device='cuda')
                for t in range(a.shape[-1]):
                    active=fun.last>0
                    if t%8==0 and not active.any().item():break
                    act=net(env.edges,env.info(),None).argmax(1)
                    env.advance(act,active)
                    scores[0]+=fun(env.edges)
                    scores[1]+=fun.pair_last
                assert not fun.last.any()
                pooled,pair=(scores/n0).mean(1).tolist()
                if group=='E11': assert abs(pooled-ck['metrics']['val_objective'])<1e-6
                row=[group,step,int(step==best),pooled,pair]
                writer.writerow(row)
                results.append(row)
                f.flush()
            print('stored best',row,'best by equal pairs',min(results,key=lambda x:x[-1]),flush=True)
if __name__=='__main__':
    tails()
    validation()
