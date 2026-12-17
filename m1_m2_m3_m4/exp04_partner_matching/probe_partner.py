"""Hold weights fixed and intervene on partner identity, count and sampling seed."""
import argparse
from pathlib import Path
import numpy as np
import torch

from partner_policy import PartnerEnv, PartnerPolicy, SEEDS, read, evaluate
from benchmark_partner import load
from analyze_paths import write


@torch.no_grad()
def probe(root):
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = read('val_uv')
    rows = []
    for training in ('sample', 'shuffle', 'all'):
        for seed in SEEDS:
            trained, _ = load(root,training,seed,'best')
            reference = PartnerEnv(graphs, training)
            initial = trained.actor(reference.edges,reference.info(),reference.observation())
            for inference, rng in [('sample',17041),('shuffle',17041),('all',17041),
                                   ('sample',17042),('sample',17043)]:
                actor = PartnerPolicy(inference).actor.cuda().eval()
                actor.load_state_dict(trained.actor.state_dict())
                env = PartnerEnv(graphs,inference,rng)
                logits = actor(env.edges,env.info(),env.observation())
                delta = (initial[env.alive]-logits[env.alive]).abs().mean()
                changed = int((initial.argmax(1)!=logits.argmax(1)).sum())
                if inference == training and rng == 17041:
                    assert changed == 0 and delta == 0
                scores = evaluate(actor, graphs, inference, rng)
                rows.append(dict(trained=training,seed=seed,inference=inference,rng=rng,
                                 graphs=len(scores),rcf=np.mean(scores),
                                 changed_first=changed,mean_abs_logit_change=float(delta)))
    write(root/'probe.csv',rows)
    for training in ('sample','shuffle','all'):
        for inference in ('sample','shuffle','all'):
            group = [r for r in rows if r['trained']==training and r['inference']==inference and r['rng']==17041]
            print(training,inference,np.mean([r['rcf'] for r in group]),
                  sum(r['changed_first'] for r in group))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    probe(p.parse_args().root)
