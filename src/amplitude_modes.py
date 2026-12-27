"""Amplitude selectors. Rows of a are modal coefficients, not QR coordinates."""
import numpy as np
import torch
from selected_okhs import amplitudes, qr

GLOBAL = ('encoder','decoder','propagated')
RULES = ('amplitude','initial','energy','rms','rescaled')


def scores(a,h,blocks,train,keep,scale=None):
    """Return [candidate, sample] scores; h includes t=0 followed by future times.

    blocks and keep are [candidate, coordinate]. The same integer labels both
    members of a conjugate plane. keep excludes mandatory coordinates.
    """
    if (a.ndim!=3 or h.ndim!=4 or train.ndim!=3 or h.shape[1]<2
            or a.shape[::2]!=train.shape[::2] or a.shape[::2]!=h.shape[:3:2]
            or a.shape[::2]!=blocks.shape or keep.shape!=blocks.shape
            or not all(np.isfinite(v).all() for v in (a,h,train))
            or not keep.any(axis=1).all() or not train.shape[1]):
        raise ValueError('Misaligned modal coefficients, responses or blocks')
    same = blocks[:,:,None]==blocks[:,None,:]
    if (same & (keep[:,:,None]!=keep[:,None,:])).any():
        raise ValueError('A conjugate pair cannot be split')
    if scale is None:
        scale = np.ones_like(blocks,dtype=float)
    if (scale.shape!=blocks.shape or not np.isfinite(scale).all() or (scale<=0).any()
            or (same & (scale[:,:,None]!=scale[:,None,:])).any()):
        raise ValueError('Use one positive scale per real block')
    coeff = a*keep[:,None,:]
    # Zero cross terms between distinct modes; keep phase within a conjugate block.
    def power(response):
        v = response.transpose(0,2,1,3).reshape(len(h),a.shape[2],-1)
        gram = (v@v.swapaxes(1,2))*same/response.shape[1]
        return ((coeff@gram)*coeff).sum(2)
    variance = (same@np.mean(train**2,axis=1)[...,None]).squeeze(-1)
    normalized = np.divide(coeff**2,variance[:,None],out=np.zeros_like(coeff),
                           where=variance[:,None]>0)
    return dict(amplitude=(coeff**2).sum(2),initial=power(h[:,:1]),
                energy=power(h[:,1:]),rms=normalized.sum(2),
                rescaled=((coeff*scale[:,None])**2).sum(2))


def units(blocks):
    """Deterministic change of units, independent of trajectory and errors."""
    return 10.**np.random.default_rng(23071).uniform(-1,1,int(blocks.max())+1)[blocks]


def checked_scores(a,h,blocks,train,keep):
    s = units(blocks)
    original = scores(a,h,blocks,train,keep,s)
    transformed = scores(a*s[:,None],h/s[:,None,:,None],blocks,train*s[:,None],keep)
    for key in ('energy','initial','rms'):
        np.testing.assert_allclose(original[key],transformed[key],atol=1e-12,rtol=1e-7)
    np.testing.assert_allclose(original['rescaled'],transformed['amplitude'])
    return original


class Four:
    """Use the actual B, C and prefix correction of a saved four-coordinate bank."""
    @torch.no_grad()
    def __init__(self,bank,times,n,x,core=()):
        self.bank,self.n = bank,n
        self.ids = bank.ids.numpy()
        self.blocks = bank.incidence.argmax(0)[bank.ids].numpy()
        self.keep = ~np.isin(self.ids,core)
        q,evolution,(p,d,_,e) = bank.transfers(times)
        self.p = p
        full = e@torch.linalg.solve(p,bank.base.decoder)
        self.full_h = torch.cat((full[:1],full[n:]),0)[:,bank.ids].transpose(0,1).numpy()
        self.q = q
        self.r = qr(p.T[bank.ids].transpose(1,2))[1]
        self.h = evolution@bank.c[:,None]
        # P_S = Q_S R_S.  A_Q H_Q = (A_Q R_S)(R_S^-1 H_Q).
        modal_h = torch.linalg.solve(self.r[:,None],self.h)
        self.response = torch.cat((modal_h[:,:1],modal_h[:,n:]),1).numpy()
        self.spectral = int(d.diag()[bank.ids].sum(1).argmax())
        self.train = self.coefficients(x[:,:n]).numpy()@self.r.numpy()

    @torch.no_grad()
    def coefficients(self,obs):
        obs = torch.as_tensor(obs,dtype=torch.float64)
        if (obs.ndim!=3 or not len(obs) or obs.shape[1:]!=(self.n,self.h.shape[-1])
                or not torch.isfinite(obs).all()):
            raise ValueError('Pass the measured prefix only')
        prior = (self.bank.base.encode(obs[:,0])@self.q)@self.bank.b
        return amplitudes(self.h,obs,prior,self.bank.anchor)

    @torch.no_grad()
    def run(self,obs):
        """Only measured data enters this function. Output order [set, batch, ...]."""
        amp = self.coefficients(obs)
        a = (amp@self.r).numpy()
        future = self.h[:,self.n:]
        paths = (amp@future.transpose(1,2).flatten(2)).reshape(
            len(amp),len(obs),len(future[0]),future.shape[-1]).numpy()
        score = checked_scores(a,self.response,self.blocks,self.train,self.keep)
        return paths,score

    @torch.no_grad()
    def from_encoder(self,x0):
        # Same coefficient and same readout for a given block in every subset.
        z = self.bank.base.encode(torch.as_tensor(x0,dtype=torch.double))
        a = (z@self.p)[:,self.bank.ids].transpose(0,1).numpy()
        basic = scores(a,self.full_h,self.blocks,np.ones_like(a[:,:1]),self.keep)
        return {key:basic[name] for key,name in zip(GLOBAL,RULES[:3])}

    def predict(self,obs,rule='amplitude'):
        if rule not in RULES+GLOBAL:
            raise ValueError('Unknown selector')
        paths,score = self.run(obs)
        if rule in GLOBAL:
            score = self.from_encoder(obs[:,0])
        idx = score[rule].argmax(0)
        return paths[idx,np.arange(len(idx))],self.ids[idx]


def pair_inputs(utility,x0):
    """Full-decoder contributions for the archived two-coordinate experiment."""
    m = utility.model
    _,a = utility.amplitudes(x0)
    _,train = utility.amplitudes(utility.initial)
    by_id,offset = {},0
    for i in m.all_ids:
        width = 1 if m.eig[i].imag==0 else 2
        by_id[i] = m.full_readout[offset:offset+width]
        offset += width
    responses,blocks = [],[]
    for pair in m.pairs:
        rows,ids = [],[]
        for i in pair:
            f = np.r_[1.,m.flow[:,i]]
            if len(by_id[i])==1:
                rows.append(f.real[:,None]*by_id[i][0])
                ids.append(i)
            else:
                rows.extend([np.column_stack((f.real,f.imag))@by_id[i],
                             np.column_stack((-f.imag,f.real))@by_id[i]])
                ids.extend([i,i])
        blocks.append(ids)
        responses.append(np.stack(rows,axis=1))
    return (a.transpose(1,0,2),np.stack(responses),np.array(blocks),
            train.transpose(1,0,2),np.ones((len(blocks),2),dtype=bool))
