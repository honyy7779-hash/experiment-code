"""Algebraic, graph, and policy controls. No training writes."""
from policy import *
from m2.exp08_coverage_relay.coverage_actor import factors,unit_relay,scaled_relay,second
from m2.exp07_relation_attention.relation import RelationActor
from m2.exp02_multiscale_paths.path_actor import Wedges
from types import SimpleNamespace
from train_coverage import rollout


def check():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(2026)
    graphs=tuple(x[:24] for x in read('val_uv'))
    env=Communication(*graphs)
    for step in range(11):
        e=env.edges
        a=e.double()
        q=unit_relay(a)
        _,ref=Wedges(a).local(a)
        torch.testing.assert_close(q[...,0],ref,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(scaled_relay(a.float())[...,0],features('UnitLocal',e,env.weights)(e)[:,:,-2],atol=2e-5,rtol=1e-5)
        d=a.sum(-1,keepdim=True)
        two=second(a)
        assert not (two&e).any() and not two.diagonal(dim1=-2,dim2=-1).any()
        k=two.sum(-1,keepdim=True)
        for code in ('B','C','D','E','F','G','CQ','BQ'):
            w,m=factors(a,code)
            assert torch.equal(w,a+.5*two if code in ('D','E') else a)
            for layer in (0,1):
                ext=code in ('C','E','CQ') or code==('F','G')[layer]
                assert torch.equal(m[:,layer],(d+.5*k if ext else d)[:,layer])
        if step<10:
            env.step(torch.rand_like(env.alive.float()).masked_fill(~env.alive,-1).argmax(1))
    # Star, triangle, and a four-cycle with two parallel branches.
    a=torch.tensor([[[0,1,1,1],[1,0,0,0],[1,0,0,0],[1,0,0,0]],
                    [[0,1,1,0],[1,0,1,0],[1,1,0,0],[0,0,0,0]],
                    [[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,1,0]]],dtype=torch.float)
    torch.testing.assert_close(unit_relay(a)[...,0],torch.tensor([[3.,0,0,0],[1/3,1/3,1/3,0],[.5,.5,.5,.5]]))
    assert second(a)[2].sum()==4
    print('PASS unique endpoint counts, unit-current wedge reference, layer masks and cascade')
    e,x=env.edges,env.info()
    before=e.clone()
    torch.manual_seed(2026)
    base=ActorCritic(32).cuda()
    rng=torch.get_rng_state()
    ref=base(e,x,None,True)
    ix=torch.randperm(e.size(-1),device=e.device)
    ep=e[:,:,ix][:,:,:,ix]
    for g in GROUPS:
        torch.manual_seed(2026)
        net=Policy(g).cuda()
        assert rng.equal(torch.get_rng_state())
        for k,v in base.state_dict().items():
            assert net.state_dict()[k].equal(v)
        actor=net.actor
        build=features(g,e,env.weights)
        f=build(e) if build else None
        fp=features(g,ep,env.weights[:,ix][:,:,ix])(ep) if build else None
        got=net(e,x,f,True)
        assert all(v.equal(w) for v,w in zip(got,ref)),g
        (got[0][env.alive].sum()+got[2]).backward()
        with torch.no_grad():
            for name in ('q_out','out'):
                if hasattr(actor,name):
                    w=getattr(actor,name).weight
                    assert w.grad.norm()>0
                    w.normal_(0,.1)
            if g in LOCAL:
                actor.path_mix.normal_(0,.05)
            z=actor(e,x,f)
            torch.testing.assert_close(z[:,ix],actor(ep,x,fp),rtol=1e-5,atol=3e-6)
            assert torch.isneginf(z).equal(~env.alive) and e.equal(before)
            if g in ('B','E'):
                old=RelationActor({'B':'R0','E':'R0h'}[g]).cuda()
                old.load_state_dict(actor.state_dict())
                assert old(e,x).equal(z)
            if g in ('Local','UnitLocal','CQ'):
                batch=rollout(net,graphs,SimpleNamespace(gamma=1.,lam=.95))
                z=actor(batch['edges'],batch['info'],batch.get('weight'))
                logp=z.log_softmax(1).gather(1,batch['action'][:,None]).flatten()
                torch.testing.assert_close(logp,batch['old_logp'],atol=5e-6,rtol=1e-5)
        print('PASS',g)

if __name__=='__main__':
    check()
