"""Scores for a real rank-two modal forecast over a fixed discrete horizon."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from cheap_modes import design, block_matrix
from operators import quadrature


def relative_defect(model, x, t, q):
    """Scale-independent squared integral residual per complex eigenfunction."""
    ends = np.unique(np.linspace(1,len(t)-1,16).round().astype(int))
    nodes,w = quadrature(x,t,t[ends],q,12,'cpu')
    initial = model.encode(x[:,0]) @ model.vectors
    target = model.encode(x[:,ends]) @ model.vectors
    integral = np.einsum('beqm,eq->bem',model.encode(nodes.numpy()) @ model.vectors,w.numpy())
    residual = target-initial[:,None]-integral*model.eig
    return (np.sum(abs(residual)**2,axis=(0,1)) /
            np.maximum(np.sum(abs(target)**2,axis=(0,1)),1e-30))


def templates(model):
    """H[p,i,t,d] maps coordinate i to physical output d at time t for pair p."""
    out = []
    for pair,c in zip(model.pairs,model.readouts):
        f = model.flow[:,list(pair)]
        if len(pair)==2:
            h = f.real.T[:,:,None]*c[:,None,:]
        else:
            z = f[:,0]
            # (u+iv)(a+ib) = (ua-vb) + i(ub+va).
            h = np.stack([np.column_stack((z.real,z.imag))@c,
                          np.column_stack((-z.imag,z.real))@c])
        out.append(h)
    return np.stack(out)


class Utility:
    """Fit scalar response projections. Selection needs only the new initial state."""
    def __init__(self, model, initial, outputs, defect):
        self.model = model
        self.defect = np.asarray(defect)
        self.h = templates(model)
        if (initial.ndim!=2 or len(initial)<initial.shape[1]+1 or
                outputs.shape!=(len(initial),*self.h.shape[2:]) or
                self.defect.shape!=model.eig.shape or np.any(self.defect<0) or
                not all(np.isfinite(a).all() for a in (initial,outputs,self.defect))):
            raise ValueError('Expected aligned finite historical data and nonnegative defects')
        features = self.h.reshape(len(model.pairs),2,-1)
        target = np.einsum('nd,pid->npi',outputs.reshape(len(outputs),-1),features)/features.shape[-1]
        self.fit_projections(initial,target)

    def fit_projections(self,initial,target):
        self.center = initial.mean(0)
        self.scale = np.maximum(initial.std(0),1e-12)
        features = self.h.reshape(len(self.model.pairs),2,-1)
        self.gram = features @ features.swapaxes(1,2)/features.shape[-1]
        self.pair_defects = np.array([[self.defect[p[0]],self.defect[p[-1]]] for p in self.model.pairs])
        self.real_pairs = np.array([len(p)==2 for p in self.model.pairs])
        self.initial = initial
        self.target = target
        self.interpolator = RBFInterpolator((initial-self.center)/self.scale,target,
                                           kernel='cubic',degree=1,smoothing=1e-8)

    @classmethod
    def from_projections(cls,model,initial,target,defect):
        """Reconstruct the selector without loading any historical future states."""
        obj = cls.__new__(cls)
        obj.model, obj.h, obj.defect = model,templates(model),defect
        if target.shape != (len(initial),len(model.pairs),2):
            raise ValueError('Expected two projection values per pair')
        obj.fit_projections(initial,target)
        return obj

    def amplitudes(self,x):
        x = np.atleast_2d(np.asarray(x,dtype=float))
        if x.ndim!=2 or x.shape[1]!=len(self.center) or not np.isfinite(x).all() or not len(x):
            raise ValueError('Expected finite physical initial states')
        modal = self.model.encode(x) @ self.model.vectors
        a = np.stack([design(modal,p,self.model.eig) for p in self.model.pairs],axis=1)
        return modal,a

    def components(self,x):
        """Split the cross term equally. A complex conjugate pair is one indivisible block."""
        _,a = self.amplitudes(x)
        b = self.interpolator((np.atleast_2d(x)-self.center)/self.scale)
        return a*(2*b-np.einsum('pij,bpj->bpi',self.gram,a))

    def scores(self,x):
        return self.components(x).sum(axis=-1)

    def forecast(self,x):
        ids = self.scores(x).argmax(axis=1)
        _,a = self.amplitudes(x)
        y = np.einsum('bi,bitd->btd',a[np.arange(len(ids)),ids],self.h[ids])
        return [self.model.pairs[i] for i in ids],y

    def controls(self,x):
        """Return scores and penalties without passing test targets to the selector."""
        modal,a = self.amplitudes(x)
        b = self.interpolator((np.atleast_2d(x)-self.center)/self.scale)
        ga = np.einsum('pij,bpj->bpi',self.gram,a)
        power = (a*ga).sum(-1)
        diagonal = a*a*self.gram.diagonal(axis1=1,axis2=2)
        separate = np.where(self.real_pairs,diagonal.sum(-1),power)
        penalty = np.where(self.real_pairs,(diagonal*self.pair_defects).sum(-1),
                           power*self.pair_defects[:,0])
        linear = 2*(a*b).sum(-1)
        # Literal energy criterion: use one readout per mode from the full decoder.
        # Compute the actual real signal of a complex block, including its phase.
        m = self.model
        cursor,energy = 0,{}
        for i in m.all_ids:
            size = 1 if m.eig[i].imag==0 else 2
            f = modal[:,None,i]*m.flow[None,:,i]
            z = block_matrix(f[...,None],0,np.array([m.eig[i]]))
            contribution = z @ m.full_readout[cursor:cursor+size]
            energy[i] = np.mean(contribution**2,axis=(1,2))
            cursor += size
        def energy_score(alpha):
            return np.stack([sum(energy[i]/(1+alpha*self.defect[i]) for i in ids)
                             for ids in m.pairs],axis=1)
        return dict(utility=linear-power,independent=linear-separate,pair_energy=power,
                    penalty=penalty,energy_score=energy_score)
