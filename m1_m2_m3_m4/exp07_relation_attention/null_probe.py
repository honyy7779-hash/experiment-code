"""Quantify finite precision and role of shared object pairing at frozen weights."""
from pathlib import Path
import torch
from policy import Communication, read, SEEDS, load_actor, permutation, pack
from diagnostics import write,common_states
from m2.exp07_relation_attention.relation import types

@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    stats=[]
    for edges,info,t in common_states():
        # CPU double precision isolates real changes from sparse accumulation noise.
        e=edges.cpu()
        x=info.cpu().double()
        live=e[:,0].any(-1)
        eligible=(e[:,0]&e[:,1]).sum(-1)>=2
        ids=torch.arange(e.size(-1)).expand_as(e[:,0])
        for seed in SEEDS:
            actor,_=load_actor(root,'R1',seed,device='cpu')
            # Original model takes float() on edges and features. Use the recorded
            # sender/gate inputs from FP32, then redo the whole message branch in FP64.
            captured=[]
            hook=actor.sender.register_forward_pre_hook(lambda m,args:captured.append(args[0]))
            actor(e,x.float())
            hook.remove()
            h=captured[0].double()
            actor.double()
            base=actor.messages(e.double(),h,None)
            ident=actor.messages(e.double(),h,pack(e,ids.int()))
            null=float((base-ident).abs().max())
            assert null<1e-12
            for draw in (73001,73002,73003):
                rng=torch.Generator(device='cuda').manual_seed(draw)
                p=permutation(edges,'R3.1',rng).cpu()
                only_singles=torch.where(types(e)==3,ids.int(),p)
                same=actor.messages(e.double(),h,pack(e,only_singles))
                assert torch.equal(ident,same)
                paired=actor.messages(e.double(),h,pack(e,p))
                delta=(paired-ident).abs().amax((1,3))
                assert not delta[~eligible].any()
                stats.append(dict(stage=t,seed=seed,draw=draw,nodes=int(live.sum()),
                                  eligible=int(eligible.sum()),null_max=null,
                                  changed_1e12=int((delta>1e-12).sum()),
                                  changed_1e6=int((delta>1e-6).sum()),
                                  median_eligible=float(delta[eligible].median()),max_change=float(delta.max())))
    write(root/'null_probe.csv',stats)
    print('FP64 reference checks',len(stats),'maximum identity drift',max(r['null_max'] for r in stats))


if __name__=='__main__':
    run(Path('runs/main'))
