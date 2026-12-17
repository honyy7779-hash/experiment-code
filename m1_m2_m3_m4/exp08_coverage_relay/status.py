"""Report mean validation history and the best recorded update for each training seed."""
import json
from pathlib import Path
from statistics import mean
import sys

def history(root,g,s):
    return [json.loads(r) for r in (root/g/str(s)/'train.jsonl').read_text().splitlines()]


def status(root):
    for g in sorted(root.glob('*')):
        logs=[[json.loads(r) for r in f.read_text().splitlines()] for f in sorted(g.glob('*/train.jsonl'))]
        if not logs:
            continue
        print(g.name,len(logs),*[f'{mean(t["rcf"] for t in z):.6f}' for z in zip(*logs)],
              'best', [min(h,key=lambda r:r['rcf'])['update'] for h in logs if h])

if __name__=='__main__':
    status(Path(sys.argv[1] if len(sys.argv)>1 else 'runs/main'))
