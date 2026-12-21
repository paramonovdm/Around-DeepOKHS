"""Two common real coordinates plus a trajectory-specific two-dimensional complement."""
import numpy as np
import torch
from torch import nn
from pathlib import Path
from selected_okhs import Selected, Reference, layout
from common_base import base


def pairs_for(m):
    """A conjugate plane is an indivisible pair, including when forming complements."""
    return layout(m.base.matrix.detach().numpy(),2)[3]


def contains(pairs,sets):
    return (pairs[:,None,:,None]==sets[None,:,None,:]).any(-1).all(-1)


@torch.no_grad()
def best_pair(pairs,sets,proxy_losses,actual_losses):
    """For each mandatory pair select complements by proxy; rank pairs on validation."""
    allowed = contains(pairs,sets)
    if not allowed.any(1).all() or proxy_losses.shape!=actual_losses.shape:
        raise ValueError('Expected compatible pairs and aligned validation losses')
    indices = proxy_losses[None].masked_fill(~allowed[:,:,None],torch.inf).argmin(1)
    risk = actual_losses.gather(0,indices).mean(1)
    i = int(risk.argmin())
    return pairs[i].clone(),allowed[i].nonzero().flatten(),risk


@torch.no_grad()
def restrict(m,ids):
    if ids.ndim!=1 or not len(ids) or int(ids.min())<0 or int(ids.max())>=len(m.ids):
        raise ValueError('Invalid candidate indices')
    for name in ('ids','mask','anchor'):
        setattr(m,name,getattr(m,name)[ids].clone())
    for name in ('b','c'):
        setattr(m,name,nn.Parameter(getattr(m,name)[ids].clone()))


def normalized_loss(z,r,q,idx):
    """Frequency-weighted closure of each selected space on the whole training set."""
    z,r = z.flatten(0,1),r.flatten(0,1)
    used,counts = idx.unique(return_counts=True)
    a = q[used]
    gram = a.mT@(z.T@z/len(z))@a
    error = a.mT@(r.T@r/len(r))@a
    k = a.shape[-1]
    ridge = 1e-9*gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1e-12)
    normal = gram+ridge[:,None,None]*torch.eye(k,dtype=z.dtype)
    scores = torch.linalg.solve(normal,error).diagonal(dim1=1,dim2=2).mean(1)
    return (scores*counts).sum()/len(idx)


class Common(Selected):
    def __init__(self,baseline):
        super().__init__(baseline,4)

    @torch.no_grad()
    def prepare(self,batch,val,ref,method):
        n = batch.n
        self.initialize(batch.x,val,batch.times,n)
        y,_,_,_ = self.run(val[:,:n],batch.times,'utility',ref)
        proxy = (y[:,:,n:]-ref).square().mean((2,3))
        actual = (y[:,:,n:]-val[:,n:]).square().mean((2,3))
        pairs = pairs_for(self)
        core,kept,risk = best_pair(pairs,self.ids,proxy,actual)
        if method in ('free','unrestricted'):
            kept = torch.arange(len(self.ids))
        elif method=='single':
            kept = kept[actual[kept].mean(1).argmin()].reshape(1)
        elif method not in ('common','masked'):
            raise ValueError(method)
        restrict(self,kept)
        return dict(core=core,kept=kept,risks=risk,pairs=pairs)

    def objective_terms(self,batch,ref,active):
        n = batch.n
        y,idx,w,q = self.run(batch.x[:,:n],batch.times,'utility',ref)
        f = (y[idx,torch.arange(len(idx)),n:]-batch.x[:,n:]).square().mean()
        z = self.base.encode(batch.target,batch.fixed_target)
        integral = torch.einsum('beqk,eq->bek',self.base.encode(batch.nodes,batch.fixed_nodes),
                                batch.weights)
        r = z-self.base.encode(batch.x[:,:1])-integral@w
        i = normalized_loss(z,r,q,idx) if active else r.square().mean()
        rec = (z@self.base.decoder-batch.target).square().mean()
        return torch.stack((f,i,rec))


def load_bank(path):
    path = Path(path)
    obj = torch.load(path,weights_only=True,map_location='cpu')
    m = Common(base(obj['case'],obj['seed'],path.parents[3]))
    restrict(m,obj['kept'])
    if not torch.equal(m.ids,obj['weights']['ids']):
        raise ValueError('Changed spectral layout')
    m.load_state_dict(obj['weights'])
    return m.eval(),obj


@torch.no_grad()
def predict_common(path,observed):
    """Only the measured prefix is accepted. Return future, common IDs and extra IDs."""
    m,obj = load_bank(path)
    if obj['method'] not in ('masked','common','single'):
        raise ValueError('Expected a model trained with a common pair')
    obs = torch.as_tensor(observed,dtype=torch.float64)
    n = obj['n']
    if (obs.ndim!=3 or not len(obs) or obs.shape[1:]!=(n,m.c.shape[2])
            or not torch.isfinite(obs).all()):
        raise ValueError('Pass exactly the known finite prefix as [batch, time, coordinate]')
    ref = Reference(obj['history'].numpy(),n)(obs[:,0])
    y,idx,_,_ = m.run(obs,obj['times'],'utility',ref)
    ids = m.ids[idx]
    other = ids[~torch.isin(ids,obj['core'])].reshape(len(obs),2)
    return y[idx,torch.arange(len(obs)),n:].numpy(),obj['core'].numpy(),other.numpy()
