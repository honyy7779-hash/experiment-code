from pathlib import Path
import torch,numpy as np
root=Path(__file__).resolve().parent
for key in ['train_gmm','val_gmm']+[f'test_{n}_gmm' for n in [30,40,50,100,200]]:
 a,v,w=torch.load(root/'data'/(key+'.pt'),map_location='cpu',weights_only=True)
 ratios=[]
 for x,mask in zip(a.numpy(),v.numpy()):
  live=mask.copy()
  while True:
   new=live & (x[:,:,live].sum(2)>0).all(0)
   if np.array_equal(new,live):break
   live=new
  ratios.append(live.sum()/mask.sum())
 q=np.quantile(ratios,[0,.05,.5,.95,1])
 print(key,len(a),'below_80pct',sum(np.array(ratios)<.8),'ratio_quantiles',q)
