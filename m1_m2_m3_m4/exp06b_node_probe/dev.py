"""Evaluate one direction setting selected on validation. No training or model selection on development."""
from probe import EXP, Probe, SEEDS, evaluate, load_actor, torch, np, csv, argparse, Path
from development import SETS, read_dev
from policy import Communication

@torch.no_grad()
def run(out):
    torch.backends.cuda.matmul.allow_tf32=False
    data={k:read_dev(*k) for k in SETS}
    with (out/'development.csv').open('x',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['budget','seed','id','family','N','base','favor_control'])
        for budget in [2500,5000]:
            root=EXP/'runs/main'
            if budget==5000:
                root=root/'extended'
            with (root/'scores.csv').open() as stream2:
                ref={(int(r['seed']),r['id']):float(r['rcf']) for r in csv.DictReader(stream2)
                     if r['group']=='N0' and r['checkpoint']=='best'}
            assert len(ref)==4800
            results=[]
            for s in SEEDS:
                model,_=load_actor(root,'N0',s)
                net=Probe('N0').cuda().eval()
                net.load_state_dict(model.state_dict())
                net.trace={}
                net.forced=torch.tensor([.25,.75],device='cuda').view(1,2,1,1)
                entries=[]
                for (f,n),graphs in data.items():
                    scores=evaluate(net,graphs)[:,0]
                    for i,v in enumerate(scores):
                        key=f'dev_{n}_{f}_{i}'
                        v0=ref[s,key]
                        entries.append((v0,v))
                        w.writerow([budget,s,key,f,n,v0,v])
                assert len(entries)==1600 and np.isfinite(entries).all()
                results.append(entries)
                a,b=np.mean(entries,0)
                print(budget,s,a,b,100*(1-b/a),flush=True)
            for name,part in [('all',slice(None)),('ER',slice(800)),('BA',slice(800,None))]:
                a,b=np.mean(np.array(results)[:,part,:],axis=(0,1))
                print(budget,name,a,b,100*(1-b/a),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    run(p.parse_args().output)
