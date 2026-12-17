"""Small-scale reward comparison on the archived synthetic graph suite only."""
import csv,sys,time,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'m1_m4'/'exp01_factorial'))
from core import (MultiDismantler, Replay, Learner, Env, read, multistep, CFG, BASE, HERE, sha, torch, np)
from electric import Function,conductance
METRICS=['pooled','pair','layer','audc']
D=16
UPDATES=5000
B=500
SEED=2026
class Signals(Function):
    def __init__(self,edges,w):
        self.w=w.double()
        start=conductance(edges,self.w)
        self.mean=(start.sum((2,3))/(start>0).sum((2,3)).clamp_min(1)).clamp_min(1e-20)[:,:,None,None]
        joint=self.fuse(start)
        self.total=joint.sum((1,2))
        self.valid=joint>0
        self.count=self.valid.sum((1,2))
        self.ref=joint.masked_fill(~self.valid,1)
        self.ref_layer=start.masked_fill(~self.valid[:,None],1)
    def values(self,c):
        joint=self.fuse(c)
        x,y=(c/self.ref_layer).unbind(1)
        layer=2*x*y/(x+y).clamp_min(1e-30)
        return torch.stack([joint.sum((1,2))/self.total, (joint/self.ref).sum((1,2))/self.count,
                            (layer*self.valid).sum((1,2))/self.count],1)
    def __call__(self,edges):
        return self.values(conductance(edges,self.w))
    def train_signal(self,edges,mode):
        c=conductance(edges,self.w)
        if mode=='layer':
            x,y=(c/self.ref_layer).unbind(1)
            return ((2*x*y/(x+y).clamp_min(1e-30))*self.valid).sum((1,2))/self.count
        joint=self.fuse(c)
        if mode=='pair': return (joint/self.ref).sum((1,2))/self.count
        assert mode=='pooled'
        return joint.sum((1,2))/self.total

@torch.no_grad()
def collect(net,data,mode,eps,replay):
    a,v,w=data
    env=Env(a,v,True)
    if mode!='audc': fn=Signals(env.edges,w)
    states,info,acts,rewards,valid=[],[],[],[],[]
    for t in range(a.size(-1)):
        active=env.rank>1
        if t and t%8==0 and not active.any().item():break
        states.append(env.edges)
        info.append(env.info())
        valid.append(active)
        random=torch.rand(v.shape,device='cuda').masked_fill(~env.edges[:,0].any(-1),-torch.inf).argmax(1)
        if eps<1:
            greedy=net(env.edges,info[-1],None).argmax(1)
            action=torch.where(torch.rand(len(a),device='cuda')<eps,random,greedy)
        else: action=random
        acts.append(action)
        price=env.advance(action,active)
        z=env.rank/env.initial if mode=='audc' else fn.train_signal(env.edges,mode).float()
        rewards.append(-price*z)
    states=torch.stack(states+[env.edges])
    info=torch.stack(info+[env.info()])
    valid=torch.stack(valid+[env.rank>1])
    t,i=valid[:-1].nonzero(as_tuple=True)
    nxt=(t+5).clamp_max_(len(acts))
    return replay.add(dict(edges=states[t,i],info=info[t,i],action=torch.stack(acts)[t,i],
        reward=multistep(torch.stack(rewards))[t,i],future=states[nxt,i],next_info=info[nxt,i],done=~valid[nxt,i]))

@torch.no_grad()
def evaluate(net,data):
    a,v,w=data
    env=Env(a,v,True)
    n0=env.alive.sum(1).double()
    fn=Signals(env.edges,w)
    active=fn.count>0
    result=torch.zeros(len(v),4,dtype=torch.float64,device='cuda')
    prev=torch.ones_like(result[:,:3])
    valid=active.clone()
    for t in range(a.size(-1)):
        if t%8==0 and not active.any().item():break
        action=net(env.edges,env.info(),None).argmax(1)
        valid &= ~active|env.edges[:,0].any(-1).gather(1,action[:,None])[:,0]
        structural=env.rank>1
        price=env.advance(action,active)
        z=fn(env.edges)
        valid &= ((z>=0)&(z<=prev+1e-8)).all(1)
        result[:,:3]+=z/n0[:,None]
        result[:,3]+=structural*price*env.rank/env.initial
        prev=z
        active=z[:,0]>0
    assert (valid&~active&(env.rank<=1)).all().item() and torch.isfinite(result).all().item()
    return result.cpu().numpy()

def train(mode,folder):
    start=time.perf_counter()
    data=read('train_uv')
    val=read('val_uv')
    torch.manual_seed(SEED)
    net=MultiDismantler(D).cuda()
    count=sum(p.numel() for p in net.parameters())
    assert count==2045
    cfg=dict(dim=D,parameters=count,updates=UPDATES,seed=SEED,envs=B,batch=CFG['batch'],lr=CFG['lr'],
             collect_every=125,target_every=1000,capacity=CFG['capacity'],epsilon_decay=2000,
             validate_every=500,reward=mode,baseline=str(BASE),reference_config=CFG,training_stop='LMCC <= 1',
             initial_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest(),
             hashes={str(p):sha(p) for p in [Path(__file__),HERE/'core.py',HERE/'electric.py',BASE/'md/model.py',BASE/'md/learner.py',HERE/'data/train_uv.jsonl',HERE/'data/val_uv.jsonl']})
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    replay=Replay(cfg['capacity'],'unit')
    learner=Learner(net,replay,cfg['batch'],cfg['lr'],True)
    episodes=0
    def gather(eps):
        nonlocal episodes
        i=episodes%len(data[0])
        collect(net,tuple(x[i:i+B] for x in data),mode,eps,replay)
        episodes+=B
    while episodes<1024:gather(1.)
    history=[]
    for u in range(UPDATES):
        if u and u%125==0:gather(1-.95*min(1.,u/cfg['epsilon_decay']))
        if u and u%1000==0:learner.target.load_state_dict(net.state_dict())
        learner.step()
        if (u+1)%500==0:
            v=evaluate(net,val).mean(0)
            assert torch.isfinite(learner.stats).all()
            row=dict(step=u+1,seconds=round(time.perf_counter()-start,3),**dict(zip(METRICS,v)))
            print(mode,row,flush=True)
            history.append(row)
            torch.save(net.state_dict(),folder/f'{u+1}.pt')
            (folder/'val.json').write_text(json.dumps(history,indent=2))
    chosen={metric:min(history,key=lambda x:x[metric])['step'] for metric in ['pair','pooled','audc','layer']}
    chosen['last']=UPDATES
    (folder/'selection.json').write_text(json.dumps(chosen,indent=2))
    print('selection',mode,chosen,flush=True)

def test(mode,folder):
    torch.backends.cuda.matmul.allow_tf32=False
    net=MultiDismantler(D).cuda().eval()
    picks=json.loads((folder/'selection.json').read_text())
    keys=['pair']+({'audc':['audc'],'pair':['pooled'],'layer':['layer'],'pooled':['pooled']}[mode])
    for step in sorted({picks[k] for k in keys}):
        net.load_state_dict(torch.load(folder/f'{step}.pt',map_location='cpu',weights_only=True))
        rows=[]
        for fam in ['er','ba']:
            for n in [30,40,50,100,200]:
                key=f'test_{n}_{fam}'
                values=evaluate(net,read(key))
                rows.extend([[f'{key}_{i}',fam,n,*r] for i,r in enumerate(values)])
        assert len(rows)==1600
        with (folder/f'test_{step}.csv').open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['id','family','N',*METRICS])
            writer.writerows(rows)
        print('test',mode,step,np.asarray([r[3:] for r in rows]).mean(0),flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in METRICS
    folder=ROOT/mode
    t0=time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.cuda.stream(torch.cuda.Stream()):
        if len(sys.argv)==2:
            folder.mkdir()
            train(mode,folder)
        test(mode,folder)
    (folder/'seconds').write_text(str(time.perf_counter()-t0))
