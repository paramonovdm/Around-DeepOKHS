"""Hard selection of real spectral subsets inside calibrated Deep OKHS."""
import numpy as np
import torch
from torch import nn
from scipy.interpolate import RBFInterpolator
from joint_okhs import flow, calibrated_model
from limited_okhs import groups


class Reference:
    """A proxy for the forecast target. Training examples never predict themselves."""
    def __init__(self, x, n):
        self.x = x[:,0].copy()
        self.y = x[:,n:].copy()
        self.fit = self._fit(self.x, self.y)

    @staticmethod
    def _fit(x, y):
        center, scale = x.mean(0), x.std(0).clip(1e-12)
        rbf = RBFInterpolator((x-center)/scale,y,kernel='cubic',degree=1,smoothing=1e-8)
        return lambda p: rbf((p-center)/scale)

    def crossfit(self):
        result = np.empty_like(self.y)
        for i in range(len(self.x)):
            ids = np.arange(len(self.x)) != i
            result[i] = self._fit(self.x[ids], self.y[ids])(self.x[i:i+1])[0]
        return torch.from_numpy(result)

    def __call__(self, x0):
        return torch.from_numpy(self.fit(np.asarray(x0)))


def layout(w, k):
    """One scalar parameter for a real root, two per conjugate block."""
    eig,v = np.linalg.eig(w)
    if not 1 <= k < len(eig):
        raise ValueError('Expected a strict reduction')
    ids, cols, vals, blocks = {}, [], [], []
    for i,value in enumerate(eig):
        if value.imag < 0:
            continue
        j = len(cols)
        cols.append(v[:,i].real)
        vals.append(value.real)
        if value.imag > 0:
            cols.append(v[:,i].imag)
            vals.append(value.imag)
        ids[i] = list(range(j,len(cols)))
        blocks.append(ids[i])
    p = np.stack(cols,axis=1)
    if np.linalg.matrix_rank(p) != len(w):
        raise ValueError('Incomplete real eigenbasis')
    subsets = [sum((ids[i] for i in g),[]) for g in groups(eig,k)]
    if not subsets:
        raise ValueError('No admissible real subset')
    mask = np.array([[b[0] in s for b in blocks] for s in subsets],float)
    incidence = np.zeros((len(blocks),len(w)))
    gen = np.zeros((len(w),len(w),len(w)))
    for i,b in enumerate(blocks):
        j = b[0]
        incidence[i,b] = 1.
        gen[j,b,b] = 1.
        if len(b)==2:
            gen[j+1,j,j+1],gen[j+1,j+1,j] = 1.,-1.
    return tuple(torch.as_tensor(a) for a in (p,vals,gen,subsets,mask,incidence))


def qr(a):
    q,r = torch.linalg.qr(a,mode='reduced')
    sign = torch.where(r.diagonal(dim1=-2,dim2=-1)<0,-1.,1.)
    return q*sign[:,None,:],r*sign[:,:,None]


def amplitudes(h, obs, prior, anchor):
    """Batch over candidate sets. Shapes [set,time,k,dim], [sample,time,dim]."""
    design = h[:,:obs.shape[1]].transpose(2,3).flatten(1,2)
    dt = design.transpose(1,2)
    residual = obs.flatten(1)[None]-prior@dt
    penalty = anchor*torch.linalg.matrix_norm(design,2).square().clamp_min(1.)
    gram = dt@design + penalty[:,None,None]*torch.eye(design.shape[-1],dtype=h.dtype)
    return prior+torch.linalg.solve(gram,dt@residual.transpose(1,2)).transpose(1,2)


def contributions(parts, ref):
    """U_i = MSE(full - i) - MSE(full), one indivisible block at a time."""
    residual = parts.sum(0)-ref
    return (parts.square()-2*parts*residual).mean((-2,-1))


class Selected(nn.Module):
    def __init__(self, base, k):
        super().__init__()
        self.base = base
        self.k = k
        self.base.matrix.requires_grad_(False)
        self.base.initial_map.requires_grad_(False)
        self.base.readout.requires_grad_(False)
        for key,value in zip(('p0','roots','gen','ids','mask','incidence'),
                             layout(base.matrix.detach().numpy(),k)):
            self.register_buffer(key,value.double() if key!='ids' else value.long())
        self.register_buffer('inverse',torch.linalg.inv(self.p0))
        self.register_buffer('eye',torch.eye(len(self.p0),dtype=torch.float64))
        gain = torch.linalg.matrix_norm(self.p0@self.gen@self.inverse,ord='fro')
        self.register_buffer('scale',1/gain.clamp_min(1.))
        self.rotation = nn.Parameter(torch.zeros_like(self.p0))
        self.shift = nn.Parameter(torch.zeros_like(self.roots))
        size = len(self.ids)
        self.b = nn.Parameter(torch.eye(k,dtype=torch.float64).repeat(size,1,1))
        self.c = nn.Parameter(torch.zeros(size,k,base.readout.shape[-1],dtype=torch.float64))
        self.register_buffer('anchor',torch.ones(size,dtype=torch.float64))

    def matrices(self):
        change = self.eye+self.rotation
        p = change@self.p0
        d = torch.einsum('i,ijk->jk',self.roots+self.shift*self.scale,self.gen)
        w = p@d@self.inverse@torch.linalg.inv(change)
        return p,d,w

    def transfers(self, times):
        p,d,w = self.matrices()
        q,r = qr(p.T[self.ids].transpose(1,2))
        e = flow(d,times)
        idx = self.ids
        blocks = e[:,idx[:,:,None],idx[:,None,:]].transpose(0,1)
        evolution = r[:,None]@blocks@torch.linalg.inv(r)[:,None]
        return q,evolution,(p,d,w,e)

    def paths(self, z0, obs, q, evolution, anchor=None):
        prior = (z0@q)@self.b
        h = evolution@self.c[:,None]
        amp = amplitudes(h,obs,prior,self.anchor if anchor is None else anchor)
        return (amp@h.transpose(1,2).flatten(2)).reshape(len(q),len(obs),len(h[0]),-1)

    @torch.no_grad()
    def initialize(self, x, val, t, n):
        q,evolution,_ = self.transfers(t)
        z = self.base.encode(x[:,0])@q
        design = torch.einsum('pbi,ptij->pbtj',z,evolution).flatten(1,2)
        scales = design.norm(dim=1,keepdim=True).clamp_min(1e-30)
        self.c.copy_(torch.linalg.lstsq(design/scales,x.flatten(0,1).expand(len(q),-1,-1),
                                         rcond=1e-10,driver='gelsd').solution/scales.transpose(1,2))
        z0 = self.base.encode(val[:,0])
        errors = []
        grid = t.new_tensor([1e-6,.01,1.,100.])
        for a in grid:
            y = self.paths(z0,val[:,:n],q,evolution,a)
            errors.append((y[:,:,n:]-val[:,n:]).square().mean((1,2,3)))
        scores,idx = torch.stack(errors).min(0)
        self.anchor.copy_(grid[idx])
        return scores

    @torch.no_grad()
    def choose(self, rule, candidates, ref, z0, obs, state):
        p,d,_,e = state
        n = obs.shape[1]
        if rule in ('utility','maps'):
            return (candidates[:,:,n:]-ref).square().mean((-2,-1)).argmin(0)
        if rule=='spectral':
            return d.diag()[self.ids].sum(1).argmax().expand(len(obs))
        if rule=='loo':
            # Full calibrated maps in the current basis. Do not refit after removal.
            c = torch.linalg.solve(p,self.base.readout)
            h = e@c
            transfer = p@h
            prior = z0@self.base.initial_map
            amp = amplitudes(transfer[None],obs,prior[None],self.base.anchor)[0]@p
            parts = torch.einsum('bi,pi,tid->pbtd',amp,self.incidence,h[n:])
            return (self.mask@contributions(parts,ref)).argmax(0)
        raise ValueError('Unknown deterministic selector')

    def run(self, obs, times, rule, ref):
        q,evolution,state = self.transfers(times)
        z0 = self.base.encode(obs[:,0])
        paths = self.paths(z0,obs,q,evolution)
        idx = None if rule=='random' else self.choose(rule,paths,ref,z0,obs,state)
        return paths,idx,state[2],q

    def losses(self, batch, rule, ref):
        n = batch.n
        paths,idx,w,_ = self.run(batch.x[:,:n],batch.times,rule,ref)
        y = paths[:,:,n:] if idx is None else paths[idx,torch.arange(len(idx)),n:]
        f = (y-batch.x[:,n:]).square().mean()
        z = self.base.encode(batch.target,batch.fixed_target)
        integral = torch.einsum('beqk,eq->bek',self.base.encode(batch.nodes,batch.fixed_nodes),
                                batch.weights)
        r = z-self.base.encode(batch.x[:,:1])-integral@w
        rec = z@self.base.decoder-batch.target
        return torch.stack([f,r.square().mean(),rec.square().mean()])


@torch.no_grad()
def load_selected(path):
    obj = torch.load(path,map_location='cpu',weights_only=True)
    m = Selected(calibrated_model(obj['case'],obj['seed']),obj['rank'])
    m.load_state_dict(obj['weights'])
    return m.eval(),obj


@torch.no_grad()
def keep_pair(model, pair):
    """Restrict a loaded forecast in place to candidates containing a real block pair."""
    pair = np.asarray(pair)
    legal = layout(model.base.matrix.detach().numpy(),2)[3].numpy()
    if (model.k!=4 or pair.shape!=(2,) or not np.issubdtype(pair.dtype,np.integer)
            or not (np.sort(legal,axis=1)==np.sort(pair)).all(1).any()):
        raise ValueError('Expected an admissible real pair of column indices')
    mask = torch.from_numpy((model.ids.numpy()[:,:,None]==pair).any(1).all(1))
    if not mask.any():
        raise ValueError('No candidate contains that pair')
    for name in ('ids','mask','anchor'):
        setattr(model,name,getattr(model,name)[mask])
    for name in ('b','c'):
        setattr(model,name,nn.Parameter(getattr(model,name)[mask],requires_grad=False))


@torch.no_grad()
def predict_selected(path, observed, random_seed=0, required_pair=None):
    """Return forecast on the future grid and real column IDs, using the saved reference."""
    model,obj = load_selected(path)
    if required_pair is not None:
        if obj['rank']!=4 or obj['rule']!='utility':
            raise ValueError('A common pair is supported for rank-four utility only')
        keep_pair(model,required_pair)
    obs = torch.as_tensor(observed,dtype=torch.float64)
    if (obs.ndim!=3 or obs.shape[1:]!=(obj['n'],model.c.shape[-1]) or not len(obs)
            or not torch.isfinite(obs).all()):
        raise ValueError('Expected only the known finite prefix, shape [batch,known,dim]')
    reference = Reference(obj['history'].numpy(),obj['n'])(obs[:,0])
    paths,idx,_,_ = model.run(obs,obj['times'],obj['rule'],reference)
    if idx is None:
        idx = torch.randint(len(paths),(len(obs),),generator=torch.Generator().manual_seed(random_seed))
    return paths[idx,torch.arange(len(obs)),obj['n']:].numpy(),model.ids[idx].numpy()
