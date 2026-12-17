from pathlib import Path
import torch, numpy as np
from scipy.sparse.csgraph import connected_components
root=Path(__file__).resolve().parent
def solve(a,alive):
 n=len(alive); group=alive.astype(np.int32)
 for _ in range(2*n+2):
  old=group.copy()
  for layer in [0,1]:
   for g in np.unique(group[group>=0]):
    ix=np.flatnonzero(group==g)
    if len(ix)<=1:
     group[ix]=-1
     continue
    k,lab=connected_components(a[layer][np.ix_(ix,ix)],directed=False)
    if k<=1:continue
    for c in range(k):
     cc=ix[lab==c]
     group[cc]=-(cc[0]+1) if len(cc)==1 else cc[0]+1
  # normalize groups, distinguish singletons and removed
  vals={}
  for i,g in enumerate(group):
   if g>=0:vals.setdefault(int(g),[]).append(i)
  group[:]=-1
  for vals_i,ix in enumerate(vals.values()):
   if len(ix)>1:group[ix]=vals_i
  if np.array_equal(group,old):break
 edges=a.copy()
 for i in range(n):
  for j in range(n):
   if group[i]<0 or group[i]!=group[j]: edges[:,i,j]=False
 live=edges.any(0).all(0)
 return live.sum(),group,edges
for key in [f'test_{n}_gmm' for n in [30,40,50,100,200]]:
 a,v,w=torch.load(root/'data'/(key+'.pt'),map_location='cpu',weights_only=True)
 counts=[];ranks=[]
 for x,mask in zip(a.numpy(),v.numpy()):
  count,grp,edges=solve(x,mask)
  counts.append(count);ranks.append(max(np.bincount(grp[grp>=0])) if (grp>=0).any() else 0)
 counts=np.array(counts); sizes=v.sum(1).numpy()
 print(key,'below80',int((counts<.8*sizes).sum()),'ratio',np.quantile(counts/sizes,[0,.05,.5,.95,1]),'N0',np.quantile(counts,[0,.5,1]))
