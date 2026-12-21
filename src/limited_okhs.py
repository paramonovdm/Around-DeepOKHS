"""Real reduced Deep OKHS models. Rows are states, columns are observables."""
from itertools import combinations
import numpy as np
import torch
from torch import nn
from cheap_modes import decoder, design
from joint_okhs import JointModel, calibrated_model, flow
from refine_modes import fit_amplitude
from modal_pool import factors
from calibrate import Q


def groups(eigenvalues, rank):
    """Enumerate real invariant subspaces without splitting complex pairs."""
    real = np.flatnonzero(eigenvalues.imag == 0)
    pairs = np.flatnonzero(eigenvalues.imag > 0)
    for count in range(rank//2+1):
        for a in combinations(real,rank-2*count):
            for b in combinations(pairs,count):
                yield a+b


def basis(p):
    q,r = torch.linalg.qr(p, mode='reduced')
    return q * torch.where(r.diagonal() < 0, -1., 1.)


class Limited(JointModel):
    def __init__(self, base, params, direct):
        super().__init__(base.net,base.spec,params)
        self.projector = nn.Parameter(torch.tensor(params['projector']))
        self.matrix = nn.Parameter(torch.tensor(params['matrix']))
        self.decoder = nn.Parameter(torch.tensor(params['decoder']))
        self.direct = direct

    def encode(self,x,fixed=None):
        return super().encode(x,fixed) @ basis(self.projector)

    def predict(self,observed,times):
        if not self.direct:
            return super().predict(observed,times)
        if (observed.ndim != 3 or observed.shape[1:] != (1,self.readout.shape[1])
                or not torch.isfinite(observed).all() or times.ndim != 1 or not len(times)
                or not torch.isfinite(times).all() or times[0] != 0
                or not torch.all(torch.diff(times)>0)):
            raise ValueError('Expected only x0, with shape [batch,1,dim]')
        prior = self.encode(observed[:,0]) @ self.initial_map
        return torch.einsum('bi,tij->btj',prior,flow(self.matrix,times)@self.readout)


@torch.no_grad()
def initialize(base, x, val, t, n, rank, direct=False):
    w = base.matrix.numpy()
    if rank >= len(w) or rank < 1:
        raise ValueError('Expected a strict reduction in rank')
    eig, v = np.linalg.eig(w)
    z = base.encode(torch.from_numpy(x)).numpy()
    zval = base.encode(torch.from_numpy(val[:,0])).numpy()
    ft = factors(t,eig,Q)
    best = np.inf
    params = None
    for ids in groups(eig,rank):
        columns = design(v,ids,eig)
        if np.linalg.matrix_rank(columns) < rank:
            continue
        p,r = np.linalg.qr(columns)
        a = p.T @ w @ p
        np.testing.assert_allclose(w@p,p@a,rtol=1e-7,atol=1e-8)
        # Evolution in the orthonormal basis p, computed via the original spectrum.
        evol = design((p.T@v)[None]*ft[:,None,:],ids,eig) @ np.linalg.inv(r)
        train = np.einsum('bi,tij->btj',z[:,0]@p,evol)
        window = slice(n,None) if direct else slice(None)
        c = decoder(train[:,window],x[:,window])
        prior = zval@p
        for anchor in ([1.] if direct else [1e-6, .01, 1., 100.]):
            amp = prior if direct else fit_amplitude(evol[:n],c,val[:,:n],prior,anchor)
            y = np.einsum('bi,tij->btj',amp,evol[n:]@c)
            score = np.mean((y-val[:,n:])**2)
            if score < best:
                best = score
                params = dict(matrix=a,projector=p,decoder=decoder(z@p,x),anchor=anchor,
                              initial_map=np.eye(rank),readout=c,ids=np.asarray(ids,dtype=int))
    if params is None:
        raise ArithmeticError('No usable spectral block')
    return params, float(best)


def load_model(case,seed,path):
    state = torch.load(path,map_location='cpu',weights_only=True)
    if (state['case'],state['seed']) != (case,seed):
        raise ValueError('Checkpoint and model identifiers differ')
    weights = state['weights']
    params = {name:weights[name].numpy() for name in
              ['projector','matrix','initial_map','decoder','readout']}
    model = Limited(calibrated_model(case,seed),dict(params,anchor=state['anchor']),state['direct'])
    model.load_state_dict(weights)
    return model.eval()


@torch.no_grad()
def predict_limited(case,seed,observed,times,path):
    model = load_model(case,seed,path)
    return model.predict(torch.as_tensor(observed,dtype=torch.float64),
                         torch.as_tensor(times,dtype=torch.float64)).numpy()
