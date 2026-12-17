"""Experiment 07. Binary topology only. Receiver rows, sender columns."""
import torch
from torch import nn
from torch.nn import functional as F
from md.model import MultiDismantler

MAIN = ('R0','R0.1','R0.2','R1','R2','R3','R3.1')
STRUCT = ('S1','S2','SM')
TWO = ('R0h','R1h','R2h')
SHUFFLE = ('R3','R3.1')
FIRST = MAIN + STRUCT
GROUPS = ('N0',) + FIRST + TWO


def types(edges):
    return 2*edges[:,0].long()+edges[:,1].long()


def permutation(edges, mode, rng):
    """Map control slot j to a data slot k. A random cycle per nonempty stratum."""
    if mode not in SHUFFLE:
        raise ValueError(mode)
    labels = types(edges)
    if mode == 'R3':
        labels = (labels>0).long()
    # Sort by type, then iid priority. Wrap the end of each block to its start.
    order = (labels+torch.rand(labels.shape,device=edges.device,generator=rng)).argsort(-1)
    group = labels.gather(-1,order)
    idx = torch.arange(order.size(-1),device=edges.device).expand_as(order)
    start = torch.where(group != group.roll(1,-1),idx,0).cummax(-1).values
    nxt = torch.where((group != group.roll(-1,-1)) | (idx==idx.size(-1)-1),start,idx+1)
    target = torch.where(group>0,order.gather(-1,nxt),order)
    return torch.empty_like(order).scatter_(-1,order,target).int()


def pack(edges, perm):
    """Cache the matched triples (i,j,k); singles need no partner under masking.

    Input pools have <=6n directed control edges. Use larger storage if necessary
    on unconstrained graphs. This runs outside the captured PPO optimizer.
    """
    b,_,n,_ = edges.shape
    aligned = edges[:,0] & edges[:,1].gather(2,perm.long())
    graph,i,j = aligned.nonzero(as_tuple=True)
    counts = aligned.sum((1,2))
    k = max(6*n,int(counts.max()))
    slot = torch.arange(len(i),device=i.device)-(counts.cumsum(0)-counts)[graph]
    out = torch.full((b,k,3),-1,dtype=torch.int32,device=i.device)
    out[graph,slot] = torch.stack((i,j,perm[graph,i,j].long()),-1).int()
    return out


def second(a):
    n = a.size(-1)
    return ((a@a)>0).masked_fill(torch.eye(n,dtype=torch.bool,device=a.device),False) & ~a.bool()


class RelationActor(MultiDismantler):
    def __init__(self, group, dim=32, width=8):
        if group not in GROUPS:
            raise ValueError(group)
        super().__init__(dim,3)
        self.group = group
        self.mode = group if group in SHUFFLE else None
        self.disabled = False
        self.trace = None
        self.width = width
        self.kind = 'R1' if group in SHUFFLE else group.rstrip('h')
        if group == 'N0':
            return
        if group == 'R0.1':
            self.stats = nn.Sequential(nn.Linear(2,width),nn.Tanh())
            self.out = nn.Linear(width,dim,bias=False)
        elif group == 'R0.2':
            self.out = nn.Linear(1,1,bias=False)
        elif group in STRUCT:
            # Ordered source roles. S2 additionally uses C1:D2, C2:D1, C2:D2.
            inputs = {'S1':3,'S2':12,'SM':3+3*3*4}[group]
            if group=='SM':
                self.scale = nn.Linear(dim,4,bias=False)
            self.encoder = nn.Sequential(nn.Linear(inputs,width),nn.Tanh())
            self.out = nn.Linear(width,1,bias=False)
        else:
            self.sender = nn.Linear(dim,width)
            self.receiver = nn.Linear(2*dim,width)
            if self.kind=='R2':
                self.query = nn.Linear(width,width,bias=False)
                self.key = nn.Linear(width,width,bias=False)
                self.value = nn.Linear(width,width,bias=False)
            else:
                self.mix = nn.Linear(2*width+1,width)
            self.out = nn.Linear(width,dim,bias=False)
        nn.init.zeros_(self.out.weight)

    def structural(self,a,states):
        overlap = a*a.flip(1)
        unique = a-overlap
        def counts(x,y):
            both = (x*y).sum(-1)
            return torch.stack((both,x.sum(-1)-both,y.sum(-1)-both),-1).log1p()
        features = [counts(a,a.flip(1))]
        if self.group=='S2':
            two = second(a).float()
            features.extend((counts(a,two.flip(1)),counts(two,a.flip(1)),counts(two,two.flip(1))))
        if self.group=='SM':
            for h in states:
                x = self.scale(h).tanh()
                features.extend((overlap@(x*x.flip(1)),unique@x,(unique@x).flip(1)))
        return self.out(self.encoder(torch.cat(features,-1)))

    def pair(self,x,y,flag):
        if self.kind=='R2':
            # Two-position attention on [own, other]. Missing partners have no value.
            q = self.query(x)
            p = ((q*(self.key(y)-self.key(x))).sum(-1,keepdim=True)*self.width**-.5).sigmoid()*flag
            return self.value(x+p*(y-x))
        return self.mix(torch.cat((x,y,flag),-1)).tanh()

    def messages(self,a,h,p):
        deg = a.sum(-1,keepdim=True)
        shared = a*a.flip(1)
        if self.group=='R0.1':
            c = shared.sum(-1,keepdim=True)
            union = deg+deg.flip(1)-c
            return self.out(self.stats(torch.cat((c.log1p(),c/union.clamp_min(1)),-1)))
        if self.group=='R0.2':
            return self.out.weight.view(1,1,1,1)*(shared@h)
        x = self.sender(h).tanh()
        gate = self.receiver(torch.cat((h,h.flip(1)),-1)).sigmoid()
        if self.kind=='R0':
            # No other-layer access before pooling. Same parameters as R1.
            pooled = (a@x)/deg.clamp_min(1)
            msg = deg*self.pair(pooled,pooled.flip(1),(deg.flip(1)>0).float())
        elif p is None:
            # Exact factorization: sender features depend on j and the other-edge bit.
            yes = self.pair(x,x.flip(1),torch.ones_like(x[...,:1]))
            no = self.pair(x,torch.zeros_like(x),torch.zeros_like(x[...,:1]))
            msg = shared@yes+(a-shared)@no
        else:
            msg = self.scrambled(a,x,p.long())
        return self.out(gate*msg)

    def scrambled(self,a,x,p):
        # Accumulate all own-only messages. Replace exactly the matched slots
        # with their interacting messages. No data-layer edge is moved.
        i,j,k = p.clamp_min(0).unbind(-1)
        valid = (p[...,0]>=0)[:,None,:,None]
        w = x.size(-1)
        destinations = torch.stack((j,k),1)[...,None].expand(-1,-1,-1,w)
        no = self.pair(x,torch.zeros_like(x),torch.zeros_like(x[...,:1]))
        own = x.gather(2,destinations)
        yes = self.pair(own,own.flip(1),torch.ones_like(own[...,:1]))
        correction = (yes-no.gather(2,destinations))*valid
        return (a@no).scatter_add(2,i[:,None,:,None].expand_as(correction),correction)

    def forward(self,edges,info,weight=None,reconstruct=False):
        if edges.dtype!=torch.bool or info.shape!=(len(edges),4):
            raise ValueError('Expected binary adjacency and four public fields')
        if self.group=='N0' or self.disabled:
            return super().forward(edges,info,None,reconstruct)
        if (self.mode is None) != (weight is None):
            raise ValueError('Provide cached permutation indices only for mismatch runs')
        if weight is not None and (weight.dtype!=torch.int32 or weight.ndim!=3 or weight.size(-1)!=3 or weight.size(0)!=len(edges)):
            raise ValueError('Invalid permutation cache')
        a = edges.float()
        deg = a.sum(-1)
        mask = deg>0
        b,_,n = deg.shape
        adj = F.pad(torch.cat((a,mask.unsqueeze(-2)),-2),(0,1)).flatten(0,1)
        x = torch.stack((deg/deg.amax(-1,keepdim=True).clamp_min(1),mask.float()),-1)
        x = F.pad(x,(0,0,0,1),value=1.).flatten(0,1)
        h = F.normalize(self.initial(x).relu(),dim=-1)
        states = []
        for t in range(self.hops):
            agg = torch.bmm(adj,h)
            if t==2 and self.group not in STRUCT:
                branch_a = a+0.5*second(a).float() if self.group in TWO else a
                delta = self.messages(branch_a,h.view(b,2,n+1,-1)[:,:,:n],weight)
                agg = agg+F.pad(delta.flatten(0,1),(0,0,0,1))
            h = self.combine(torch.cat((self.neighbor(agg),self.local(h)),-1))
            h = F.normalize(h.relu(),dim=-1)
            if self.group=='SM':
                states.append(h.view(b,2,n+1,-1)[:,:,:n])
        h = self.project(h).tanh().view(b,2,n+1,self.dim)
        other = h.flip(1)
        s = self.relation(h*other)
        own = self.relation(h.square()).sigmoid()
        if self.group in STRUCT:
            delta = self.structural(a,states)*mask.unsqueeze(-1)
            s = s+F.pad(delta,(0,0,0,1))
        alpha = (s.sigmoid()-own).sigmoid()
        if self.trace is not None:
            self.trace.update(delta=delta.detach(),alpha=alpha.detach(),h=h.detach())
        z = F.normalize(h+alpha*other,dim=-1)
        node, state = z[:, :, :-1], z[:, :, -1]
        # (node @ state.T) @ w = node * (state.T @ w), without N*d*d storage.
        hidden = self.hidden(node * self.cross(state).unsqueeze(-2)).relu()
        wedges = (deg * (deg-1)).sum(-1) * .5 * info[:, 3:4]
        aux = torch.stack((info[:, :1].expand(-1, 2), info[:, 1:3],
                           wedges, torch.ones_like(wedges)), -1)
        q_layer = F.linear(hidden, self.readout.weight[:, :-4]).squeeze(-1)
        q_layer = q_layer + F.linear(aux, self.readout.weight[:, -4:])
        q = (self.layer(state).softmax(1) * q_layer).sum(1)
        q = q.masked_fill(~mask[:, 0], -torch.inf)
        if not reconstruct:
            return q
        # 2 tr(ZᵀLZ) / directed edge count for each layer.
        lap = deg.unsqueeze(-1)*node - a @ node
        recon = (2*(node*lap).sum((0, 2, 3)) / deg.sum((0, 2)).clamp_min(1)).sum()
        return q, recon
