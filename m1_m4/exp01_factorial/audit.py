"""CPU checks for archived runs, including every stored five-step return."""
from core import *
import csv, re
from itertools import product
torch.set_num_threads(1)
audit=HERE/'audit'
audit.mkdir(exist_ok=True)
out=HERE/'evaluation'
out.mkdir(exist_ok=True)
def dump(filename,obj):
    (audit/filename).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def load(path):return torch.load(path,map_location='cpu',weights_only=True)
def signature(ck):return {k:list(v.shape) for k,v in ck['model'].items()}

def data_checks():
    seen=set()
    manifest={}
    rows=[]
    for path in sorted((HERE/'data').glob('*.jsonl')):
        a,v,w=load(path.with_suffix('.pt'))
        records=list(map(json.loads,path.read_text().splitlines()))
        assert len(records)==len(a)
        assert a.dtype==torch.bool and torch.isfinite(w).all()
        assert torch.equal(a,a.transpose(-1,-2)) and not a.diagonal(dim1=-2,dim2=-1).any()
        sizes=v.sum(1)
        degree=a.sum((2,3))/sizes[:,None]
        if not path.stem.endswith('gmm'):
            assert ((degree[:,0]-6).abs()<=.5).all()
            assert torch.equal(w>0,a[:,0])
        for j,r in enumerate(records):
            assert r['graph_id']==f'{path.stem}_{j}' and r['n']==sizes[j]
            h=hashlib.sha256(a[j].numpy().tobytes()+v[j].numpy().tobytes()).hexdigest()
            assert h==r['sha256'] and h not in seen
            seen.add(h)
            if r['family']=='ba':assert a[j,1].sum()==6*(r['n']-3)
            if path.stem.startswith('test'):rows.append((r['graph_id'],*degree[j].tolist()))
        manifest[path.stem]=dict(count=len(a),sha256=sha(path),data_sha256=sha(path.with_suffix('.pt')))
    assert len(seen)==43424 and len(rows)==2400
    with (out/'degrees.csv').open('w') as fp:
        rec=csv.writer(fp)
        rec.writerow(['id','mean_degree_C','mean_degree_D'])
        rec.writerows(rows)
    dump('data.json',manifest)
    return manifest

def rewards(path):
    count=0
    total=0.
    worst=0.
    with path.open('rb') as fp:
        for j in range(802):
            t,i,r,n,a=np.load(fp,allow_pickle=False)
            assert np.isfinite([t,i,r,n,a]).all() and (r<=0).all() and (r>=-1/30-1e-7).all()
            assert ((a>=0)&(a<50)).all()
            t,i=t.astype(int),i.astype(int)
            block=np.zeros((54,500),dtype=np.float64)
            block[t,i]=r
            ref=sum(block[t+k,i] for k in range(5))
            worst=max(worst,float(abs(ref-n).max()))
            total+=r.sum(dtype=np.float64)
            count+=len(r)
        assert fp.read(1)==b'' and worst<1e-7
    return dict(transitions=count,mean_reward=total/count,max_return_error=worst)
def trajectories(path):
    ngraphs=0
    actions=0
    extra=0
    for p in path.glob('test*.npz'):
        with np.load(p) as z:
            h,r,f,m,c=(z[k] for k in ('actions','LMCC','F','metrics','costs'))
            n=int(p.stem.split('_')[1])
            assert (f[0]==1).all() and (f[-1]==0).all() and np.isfinite(f).all()
            assert ((f[1:]-f[:-1])<=1e-9).all() and (f>=0).all()
            assert np.array_equal(h>=0,f[:-1]>0)
            if 'F_pair' in z:
                q=z['F_pair']
                assert np.isfinite(q).all() and (q[0]==1).all() and (q[-1]==0).all()
                assert np.allclose(q[1:].sum(0)/m[:,8],m[:,9])
                assert np.max(np.diff(q,axis=0))<=1.01e-9
            assert np.allclose(f[1:].sum(0)/m[:,8],m[:,0])
            assert np.allclose((r[1:]*c).sum(0)/r[0],m[:,1])
            assert np.allclose((r[:-1]>1)/n,c)
            assert np.allclose((h>=0).sum(0),m[:,4])
            assert np.allclose((f[:-1]>.1).sum(0)/m[:,8],m[:,3])
            assert np.allclose(((r[:-1]**2>r[0])*c).sum(0),m[:,2])
            if not p.stem.endswith('gmm'):assert (m[:,8]>=.8*n).all()
            actions+=int((h>=0).sum())
            extra+=int((m[:,4]>m[:,5]).sum())
            ngraphs+=len(m)
    assert ngraphs==2400
    return dict(graphs=ngraphs,legal_actions=actions,continued_graphs=extra)
def run():
    manifest=data_checks()
    root=HERE/'results'
    base=BASE/'runs/main/unit'
    model=MultiDismantler(CFG['dim'])
    ref=signature(load(base/'best.pt'))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==7925
    dump('model_signature.json',dict(parameters=7925,hops=model.hops,state_dict=ref,original_config=CFG))
    known=None
    info={}
    for g in ('original','E10','E00','E01','E11'):
        d=root/g
        if not (d/'seconds').exists():continue
        seconds=int((d/'seconds').read_text())
        assert 0<seconds<1800
        gpu=np.loadtxt(d/'gpu.csv',delimiter=',',skiprows=1,usecols=(1,2,3))
        saved=base if g=='original' else d
        rec=dict(seconds=seconds,gpu_mean_pct=float(gpu[:,0].mean()),peak_device_MiB=int(gpu[:,1].max()))
        for label in ['best','last']:
            ck=load(saved/(label+'.pt'))
            assert ck['config']==CFG and signature(ck)==ref
            model.load_state_dict(ck['model'],strict=True)
            assert all(torch.isfinite(t).all() for t in model.parameters())
            rec[label]=dict(update=ck['metrics']['update'],**trajectories(d/label))
        assert rec['last']['update']==100000
        if g!='original':
            config=json.loads((d/'config.json').read_text())
            assert config['original_config']==CFG and config['binary'] and config['baseline']==str(BASE)
            assert config['env']==('uv' if g[1]=='1' else 'gmm')
            assert config['objective']==('pair_normalized_conductance' if g[2]=='1' else 'lmcc')
            for key,val in config['hashes'].items():assert sha(BASE/key)==val
            for key,val in config.get('experiment_hashes',{}).items():
                assert sha(HERE/key)==val or (g=='E00' and sha(audit/'E00_sources'/key)==val)
            for key,val in config['manifests'].items():assert manifest[key+'_'+config['env']]['sha256']==val
            if known is None:known=config['initial_hash']
            assert config['initial_hash']==known
            logs=list(map(json.loads,(d/'train.jsonl').read_text().splitlines()))
            assert [r['update'] for r in logs]==[250]+list(range(2500,100001,2500))
            assert all(np.isfinite(list(r.values())).all() for r in logs)
            assert min(logs,key=lambda x:x['val_objective'])['update']==rec['best']['update']
            assert logs[-1]['episodes']==401000
            for step in range(5000,100001,5000):
                ck=load(d/f'step_{step}.pt')
                assert signature(ck)==ref and ck['metrics']['update']==step
            rec.update(rewards(d/'rewards.npyseq'))
            assert rec['transitions']==logs[-1]['transitions']
            rec.update(train_seconds=logs[-1]['seconds'],initial_hash=known,episodes=logs[-1]['episodes'])
        info[g]=rec
        print(g,rec,flush=True)
    dump('runs.json',info)
    (audit/'config_diff.txt').write_text(''.join(
        f"{g} env={g[1]} objective={g[2]} config=identical signature=identical initialization=identical\n"
        for g in info if g!='original'))
    (audit/'reward.txt').write_text(next(line.strip() for line in (BASE/'md/env.py').read_text().splitlines() if 'return cost, -cost' in line)+'\n'+
        'E00/E10: -cost * (LMCC_next / LMCC_initial)\nE01/E11: -cost * F_pair_next\nunit cost=1/N, gamma=1, n=5, terminal LMCC<=1\n')

if __name__=='__main__':run()
