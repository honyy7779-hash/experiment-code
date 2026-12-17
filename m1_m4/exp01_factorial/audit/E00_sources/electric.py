"""Componentwise effective conductance by a block diagonal invertible Laplacian shift."""
import torch

def conductance(edges,w):
    b,_,n,_=edges.shape
    adj=edges.flatten(0,1)
    eye=torch.eye(n,device=w.device,dtype=torch.bool)
    reach=adj|eye
    for _ in range((n-1).bit_length()):
        t=reach.float()
        reach=(t@t)>0
    # Block indicator divided by component size is the projector on ker(L).
    p=reach.double()
    p=p/p.sum(-1,keepdim=True)
    weight=edges.double()
    weight[:,0]*=w
    a=weight.flatten(0,1)
    mat=p-a
    mat.diagonal(dim1=-1,dim2=-2).add_(a.sum(-1))
    inv,code=torch.linalg.inv_ex(mat,check_errors=False)
    diag=inv.diagonal(dim1=-1,dim2=-2)
    r=diag[:,:,None]+diag[:,None,:]-inv-inv.transpose(-1,-2)
    out=torch.where(reach & ~eye,r.reciprocal(),0.)
    out.masked_fill_(code[:,None,None]!=0,float('nan'))
    return out.view(b,2,n,n)

class Function:
    def __init__(self,edges,w):
        self.w=w.double()
        c=conductance(edges,self.w)
        self.mean=(c.sum((2,3))/(c>0).sum((2,3)).clamp_min(1)).clamp_min(1e-20)[:,:,None,None]
        initial=self.fuse(c)
        self.start=initial.sum((1,2))*.5
        self.last=(self.start>0).double()
        # Both orientations are present. Diagonal and initially disconnected
        # pairs have exactly zero weight. The divisor never changes in time.
        self.pairs=(initial>0).sum((1,2))
        self.reference=torch.where(initial>0,initial,1.)
        self.pair_last=self.last.clone()

    def fuse(self,c):
        x,y=(c/self.mean).unbind(1)
        return (2*x*y)/(x+y).clamp_min(1e-30)

    def __call__(self,edges):
        fused=self.fuse(conductance(edges,self.w))
        value=fused.sum((1,2))*.5/self.start.clamp_min(1e-30)
        equal=(fused/self.reference).sum((1,2))/self.pairs.clamp_min(1)
        equal.masked_fill_((equal>self.pair_last+1e-9)|(equal<0),float('nan'))
        value.masked_fill_((value>self.last+1e-9)|(value<0),float('nan'))
        self.last=value
        self.pair_last=equal
        return value

    def reward_signal(self,edges):
        self(edges)
        return self.pair_last
