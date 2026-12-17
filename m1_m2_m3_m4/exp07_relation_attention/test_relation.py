"""Exercise zero-start, graph isolation, masked permutation and cached PPO behavior."""
from types import SimpleNamespace
from policy import *
from m2.exp07_relation_attention.relation import types,second
from train_relation import rollout


def validate(edges,mode,p):
    t=types(edges)
    count=torch.stack([(t==k).sum(-1) for k in range(4)],-1)
    ids=torch.arange(t.size(-1),device=t.device).expand_as(t)
    p=p.long()
    assert torch.equal(p.sort(-1).values,ids)
    assert torch.equal(t>0,t.gather(2,p)>0)
    if mode=='R3.1':
        assert torch.equal(t,t.gather(2,p))
        change=(count.gather(2,t)>=2)&(t>0)
    else:
        change=((t>0).sum(-1,keepdim=True)>1)&(t>0)
    assert torch.equal(p!=ids,change)


def compare_dense(actor,edges,perm):
    b,_,n,_=edges.shape
    a=edges.float()
    x=torch.rand(b,2,n,actor.width,device=a.device)
    c,d=x.unbind(1)
    ac,ad=a.unbind(1)
    p=perm.long()
    d=d.gather(1,p.reshape(b,-1,1).expand(-1,-1,x.size(-1))).reshape(b,n,n,-1)
    c=c[:,None].expand_as(d)
    ad=ad.gather(2,p)
    def direction(u,v,m,r):
        return (m[...,None]*actor.pair(u,v*r[...,None],r[...,None])).sum(2)
    ref=torch.stack((direction(c,d,ac,ad),direction(d,c,ad,ac)),1)
    got=actor.scrambled(a,x,pack(edges,perm).long())
    torch.testing.assert_close(got,ref,atol=5e-6,rtol=1e-5)


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    gen=torch.Generator(device='cuda').manual_seed(7)
    graphs=tuple(t[:25] for t in read('val_uv'))
    env=Communication(*graphs)
    e,info=env.edges,env.info()
    before=e.clone()
    torch.manual_seed(2026)
    base=ActorCritic(32).cuda()
    rng=torch.get_rng_state()
    values=base(e,info,None,True)
    ix=torch.randperm(e.size(-1),device=e.device)
    for g in GROUPS:
        torch.manual_seed(2026)
        net=Policy(g).cuda()
        actor=net.actor
        assert torch.equal(torch.get_rng_state(),rng)
        for k,v in base.state_dict().items():
            assert v.equal(net.state_dict()[k])
        p=inputs(actor,e,gen)
        got=net(e,info,p,True)
        for u,v in zip(got,values):
            assert u.equal(v),g
        if g=='N0':
            continue
        (got[0][env.alive].sum()+got[2]).backward()
        assert actor.out.weight.grad.norm().item()>0
        with torch.no_grad():
            actor.out.weight.normal_(0,.2)
            actor.trace={}
            ep=e[:,:,ix][:,:,:,ix]
            p2=None
            if actor.mode:
                raw=permutation(e,actor.mode,gen)
                validate(e,actor.mode,raw)
                compare_dense(actor,e,raw)
                p=pack(e,raw)
                p2=pack(ep,ix.argsort()[raw[:,ix][:,:,ix].long()].int())
            z=actor(e,info,p)
            h=actor.trace['h']
            s=actor.relation(h*h.flip(1))
            t=actor.relation(h.square())
            if g in STRUCT:
                s[:,:,:-1]+=actor.trace['delta']
            torch.testing.assert_close(actor.trace['alpha'],(s.sigmoid()-t.sigmoid()).sigmoid())
            torch.testing.assert_close(z[:,ix],actor(ep,info,p2),atol=3e-6,rtol=1e-5)
            assert torch.isneginf(z).equal(~env.alive)
            assert before.equal(e)
            actor.trace=None
            if g in SHUFFLE:
                data=rollout(net,graphs,SimpleNamespace(gamma=1.,lam=.95),gen)
                for epoch in range(4):
                    z=actor(data['edges'],data['info'],data['weight'])
                    l=z.log_softmax(1).gather(1,data['action'][:,None]).flatten()
                    torch.testing.assert_close(l,data['old_logp'],atol=2e-6,rtol=1e-5)
        print('PASS',g)
    for n in (1,2,6,40,50):
        for mode in SHUFFLE:
            for rate in (0.,.05,.5,1.):
                r=(torch.rand(15,2,n,n,device=e.device)<rate).triu(1)
                r=r|r.mT
                validate(r,mode,permutation(r,mode,gen))
    print('PASS empty, singleton, sparse, dense and full strata')
    # On regular rings the two layers give identical node vectors. For S even
    # arbitrary nonzero score offsets cannot change the normalized direction.
    from oracle_relation import cycles,tensors,exact
    eq=cycles('012435')
    ring=Communication(*tensors([eq]))
    assert abs(exact(eq)[2]-exact(eq)[3])>.01
    for g in STRUCT:
        actor=RelationActor(g)
        with torch.no_grad():
            actor.out.weight.fill_(1)
            actor.trace={}
            z=actor(ring.edges,ring.info())
            assert torch.allclose(z,z.mean(1,keepdim=True),atol=1e-6,rtol=0)
    print('PASS regular ring normalization degeneracy')


if __name__=='__main__':
    run()
