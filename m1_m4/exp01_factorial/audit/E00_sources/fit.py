from core import *

@torch.no_grad()
def rollout(net,graphs,uv,functional,eps=None,replay=None,log=None):
    a,v,w=graphs
    env=Env(a,v,uv)
    if functional:
        from electric import Function
        fun=Function(env.edges,w)
    full_rcf=functional and replay is None
    if full_rcf:
        n0=env.alive.sum(1).double()
        assert (fun.start>0).all()
    states,infos,acts,rewards,valid=[],[],[],[],[]
    ranks=[env.rank]
    prices=[]
    for t in range(a.size(-1)):
        structural=env.rank>1
        active=fun.last>0 if full_rcf else structural
        if t and t%8==0 and not active.any().item():break
        assert env.edges.dtype==torch.bool
        info=env.info()
        if replay is not None:
            states.append(env.edges)
            infos.append(info)
            valid.append(active)
            noise=torch.rand(v.shape,device='cuda')
            random=noise.masked_fill(~env.edges[:,0].any(-1),-torch.inf).argmax(1)
            if eps<1:
                greedy=net(env.edges,info,None).argmax(1)
                action=torch.where(torch.rand(len(a),device='cuda')<eps,random,greedy)
            else:action=random
        else:action=net(env.edges,info,None).argmax(1)
        acts.append(action)
        price=env.advance(action,active)
        prices.append(price*structural if full_rcf else price)
        ranks.append(env.rank)
        if full_rcf:
            rewards.append(-fun.reward_signal(env.edges)/n0)
        else:
            signal=fun.reward_signal(env.edges).float() if functional else env.rank/env.initial
            rewards.append(-price*signal)
    reward=torch.stack(rewards)
    if replay is None:
        return torch.cat((measures(torch.stack(ranks),torch.stack(prices)).mean(0),-reward.sum(0).mean()[None]))
    states=torch.stack(states+[env.edges])
    infos=torch.stack(infos+[env.info()])
    valid=torch.stack(valid+[env.rank>1])
    t,i=valid[:-1].nonzero(as_tuple=True)
    nxt=(t+5).clamp_max_(len(acts))
    data=dict(edges=states[t,i],info=infos[t,i],action=torch.stack(acts)[t,i],
              reward=multistep(reward)[t,i],future=states[nxt,i],next_info=infos[nxt,i],done=~valid[nxt,i])
    np.save(log,torch.stack((t.float(),i.float(),reward[t,i],data['reward'],data['action'].float())).cpu().numpy())
    return replay.add(data)

def train(exp,folder):
    start=time.perf_counter()
    uv,func=exp[1]=='1',exp[2]=='1'
    mode='uv' if uv else 'gmm'
    cfg=CFG.copy()
    assert cfg['cost']=='unit' and cfg['updates']==100000 and cfg['seed']==2026
    train=read('train_'+mode)
    val=read('val_'+mode)
    torch.manual_seed(cfg['seed'])
    net=net_init()
    replay=Replay(cfg['capacity'],'unit')
    learner=Learner(net,replay,cfg['batch'],cfg['lr'],not cfg['eager'])
    audit=dict(exp=exp,baseline=str(BASE),original_config=cfg,env=mode,objective='pair_normalized_conductance' if func else 'lmcc',
               experiment_hashes={name:sha(HERE/name) for name in ['core.py','fit.py','electric.py','score.py','group.sh']},
               reward_definition='r=-unit_cost*mean_pair(F_pair(t+1)), F_pair averaged over initially positive node pairs, frozen LMCC terminal',
               binary=True,initial_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest(),
               hashes={str(p.relative_to(BASE)):sha(p) for p in [BASE/'md/model.py',BASE/'md/learner.py',BASE/'md/env.py',BASE/'train.py',BASE/'runs/main/unit/best.pt']},
               manifests={s:sha(HERE/'data'/(s+'_'+mode+'.jsonl')) for s in ['train','val']})
    (folder/'config.json').write_text(json.dumps(audit,indent=2))
    b=cfg['envs']
    episodes=seen=last=0
    best=float('inf')
    log=(folder/'train.jsonl').open('w')
    rec=(folder/'rewards.npyseq').open('wb')
    def collect(eps):
        nonlocal episodes,seen
        j=episodes%len(train[0])
        seen+=rollout(net,tuple(t[j:j+b] for t in train),uv,func,eps,replay,rec)
        episodes+=b
    while episodes<1024:collect(1.)
    while learner.updates<cfg['updates']:
        u=learner.updates
        eps=1-.95*min(1.,u/10000.)
        if u and u%cfg['collect_every']==0:collect(eps)
        if u and u%cfg['target_every']==0:learner.target.load_state_dict(net.state_dict())
        learner.step()
        u+=1
        if u==250 or u%cfg['validate_every']==0:
            result=rollout(net,val,uv,func)
            mse,recon,audc,cs,value=torch.cat((learner.stats/(u-last),result)).tolist()
            assert np.isfinite([mse,recon,audc,cs,value]).all()
            learner.stats.zero_()
            last=u
            if not func:value=audc
            metrics=dict(update=u,episodes=episodes,transitions=seen,seconds=round(time.perf_counter()-start,3),
                         val_objective=value,val_audc=audc,val_cstar=cs,mse=mse,recon=recon)
            print(json.dumps(metrics),file=log,flush=True)
            print(exp,metrics,flush=True)
            ck=dict(config=cfg,metrics=metrics,model=net.state_dict(),exp=exp)
            if value<best:
                best=value
                torch.save(ck,folder/'best.pt')
            if u%5000==0:torch.save(ck,folder/f'step_{u}.pt')
            if u==cfg['updates']:torch.save(ck,folder/'last.pt')
    rec.close()
    log.close()

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.cuda.stream(torch.cuda.Stream()):
        train(sys.argv[1],Path(sys.argv[2]))
