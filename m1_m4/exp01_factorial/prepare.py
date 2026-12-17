from core import *
from itertools import product

folder=HERE/'data'
folder.mkdir(exist_ok=False)
seen=set()
def batch(family,n,b,rng,low):
    if family=='gmm':
        a,v=gmm(b,n,low=low,k=None,generator=rng)
        _,rank,_=mutual(a,v)
        return a,v,torch.ones_like(a[:,0],dtype=torch.float32),rank>1
    source,v,meta=generate(b,n,kind=family,low=low,k=6.,generator=rng,metadata=True)
    xy=meta['xy']
    # One radius per fixed position sample, targeting exactly 3N edges.
    dist=(xy[:,:,None]-xy[:,None]).square().sum(-1)
    upper=(v[:,:,None]&v[:,None]).triu(1)
    sorted_d=dist.masked_fill(~upper,torch.inf).flatten(1).sort(1).values
    r2=sorted_d.gather(1,3*v.sum(1,keepdim=True)-1).unsqueeze(2)
    c=(dist<=r2)&upper
    c=c|c.transpose(-1,-2)
    ctrl=torch.exp(-dist/r2)*c
    a=torch.stack((c,source.select(1,1).bool()),1)
    _,rank,live=peel(a.float(),v)
    # Positive LMCC >= 2 is sufficient for a positive fused pair.
    # For LMCC <= 1 check both-layer reachability directly.
    good=live.sum(1)*5>=v.sum(1)*4
    check=good&(rank<=1)
    if check.any():
        idx=check.nonzero().flatten()
        z=a[idx]&live[idx,None,:,None]&live[idx,None,None,:]
        for _i in range((n-1).bit_length()):
            z=z|((z.float()@z.float())>0)
        good[idx]=z.all(1).triu(1).any((1,2))
    assert ((c.sum((1,2))/v.sum(1)-6).abs()<=.5).all()
    return a,v,ctrl,good

def make(key,n,number,seed,low=None):
    rng=torch.Generator(device='cuda').manual_seed(seed)
    fams=['er','ba'] if key.endswith('uv') else [key.split('_')[-1]]
    blocks=[]
    rejected=0
    for f in fams:
        need=number//len(fams)
        acc=[]
        while need:
            a,v,w,good=batch(f,n,min(1000,need+8),rng,low)
            idx=good.nonzero().flatten()[:need]
            rejected+=int(idx[-1])+1-len(idx) if len(idx) else len(good)
            acc.append(tuple(t[idx].cpu() for t in (a,v,w)))
            need-=len(idx)
        blocks.append(tuple(torch.cat(ts) for ts in zip(*acc)))
    data=tuple(torch.stack(ts,1).flatten(0,1) for ts in zip(*blocks))
    torch.save(data,folder/(key+'.pt'))
    with (folder/(key+'.jsonl')).open('w') as log:
        for i,(a,v,w) in enumerate(zip(*data)):
            digest=hashlib.sha256(a.numpy().tobytes()+v.numpy().tobytes()).hexdigest()
            assert digest not in seen
            seen.add(digest)
            print(json.dumps(dict(graph_id=f'{key}_{i}',family=fams[i%len(fams)],n=int(v.sum()),seed=seed,sha256=digest)),file=log)
    print(key,number,'resampled',rejected,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    for j,f in enumerate(['uv','gmm']):
        make('train_'+f,50,20000,531000+j,30)
        make('val_'+f,50,CFG['validation'],532000+j,30)
    for i,(n,f) in enumerate(product([30,40,50,100,200],['er','ba','gmm'])):
        make(f'test_{n}_{f}',n,200 if n<=50 else 100,533000+i)
