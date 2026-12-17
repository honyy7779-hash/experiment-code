from core import *
from electric import conductance,Function
from scipy.sparse.csgraph import connected_components
import scipy.linalg as la

def ref(a):
    n=len(a)
    out=np.zeros_like(a,dtype=float)
    count,lab=connected_components(a,directed=False)
    for j in range(count):
        group=np.flatnonzero(lab==j)
        if len(group)==1:continue
        ix=np.ix_(group,group)
        z=a[ix]
        l=np.diag(z.sum(1))-z
        q=np.zeros_like(l)
        q[:-1,:-1]=la.inv(l[:-1,:-1])
        r=np.diag(q)[:,None]+np.diag(q)[None,:]-2*q
        np.fill_diagonal(r,np.inf)
        out[ix]=1/r
    return out

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(2026)
    err=0
    for kind in ['uv','gmm']:
        history=[]
        a,v,w=read('val_'+kind)
        env=Env(a,v,kind=='uv')
        for j in range(4):
            c=conductance(env.edges[:64],w[:64]).cpu().numpy()
            assert np.abs(c-c.transpose(0,1,3,2)).max()<1e-10
            wt=env.edges[:64].double()
            wt[:,0]*=w[:64]
            for x,y in zip(c,wt.cpu().numpy()):
                for pred,raw in zip(x,y):
                    expected=ref(raw)
                    if np.max(np.abs(pred-expected))>1e-9:
                        i0,j0=np.unravel_index(abs(pred-expected).argmax(),pred.shape)
                        print(kind,j,i0,j0,pred[i0,j0],expected[i0,j0],raw[i0,j0],np.linalg.eigvalsh(np.diag(raw.sum(1))-raw)[:18]);raise RuntimeError
                    err=max(err,np.abs(pred-expected).max())
                    assert (pred[expected==0]==0).all()
            if kind=='uv':
                for i,(g,mask) in enumerate(zip(a[:128].cpu().numpy(),v[:128].cpu().numpy())):
                    mask=mask.copy()
                    for old in history:
                        if old[i]>=0:mask[old[i]]=False
                    while True:
                        new=mask & g[:,:,mask].any(2).all(0)
                        if np.array_equal(mask,new):break
                        mask=new
                    assert np.array_equal(mask,env.alive[i].cpu().numpy())
            action=torch.rand(v.shape,device='cuda').masked_fill(~env.edges[:,0].any(-1),-torch.inf).argmax(1)
            history.append(action.masked_fill(env.rank<=1,-1).cpu().numpy())
            env.advance(action,env.rank>1)
        for n,b in [(50,500),(100,100),(200,100)]:
            if n==50:a,v,w=read('val_'+kind)
            else:a,v,w=read(f'test_{n}_'+('er' if kind=='uv' else 'gmm'))
            env=Env(a[:b],v[:b],kind=='uv')
            f=Function(env.edges,w[:b])
            assert torch.allclose(f(env.edges),torch.ones_like(f.start))
            t=time.time()
            for _ in range(20):z=f(env.edges)
            assert torch.isfinite(z).all()
            print(kind,n,'ms per batched step',(time.time()-t)*50,flush=True)
    print('max abs error',err)
    assert err<1e-9
