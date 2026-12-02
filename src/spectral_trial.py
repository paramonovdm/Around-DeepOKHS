"""Paired rank-two subspace experiment on a known self-adjoint generator."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from pymittagleffler import mittag_leffler
from scipy.linalg import subspace_angles
from operators import quadrature

ROOT = Path(__file__).resolve().parents[1]
EIG = np.array([-.15,-.35,-.8,-1.4,-2.5,-4.])
METHODS = ['closure','slow','fast','eigh','oracle']
STEPS = 400
SEEDS = range(8101,8125)


def response(t, eig, q):
    arg = t[:,None]**q*eig
    return np.exp(arg) if q==1 else mittag_leffler(arg,q,1).real


def fit_generator(x,t,q):
    ends = np.arange(2,len(t),2)
    nodes,w = quadrature(x,t,t[ends],q,24,'cpu')
    design = torch.einsum('beqd,eq->bed',nodes,w).numpy().reshape(-1,x.shape[-1])
    delta = (x[:,ends]-x[:,:1]).reshape(design.shape)
    estimated = np.linalg.lstsq(design,delta,rcond=None)[0]
    return (estimated+estimated.T)/2


def optimize(a,starts):
    # Orientation is immaterial; QR enforces rank and orthonormal columns.
    # Scale by the inferred operator norm so weights are dimensionless.
    mat = torch.as_tensor(a / np.linalg.norm(a,2))
    theta = torch.tensor(np.tile(starts,(3,1,1)),requires_grad=True)
    weights = torch.tensor(np.repeat([0.,2.,-2.],len(starts)),dtype=theta.dtype)
    opt = torch.optim.Adam([theta],lr=.035)
    for _ in range(STEPS):
        basis = torch.linalg.qr(theta).Q
        projected = basis.mT @ mat @ basis
        residual = mat@basis-basis@projected
        trace = torch.diagonal(projected,dim1=-2,dim2=-1).sum(-1)
        loss = residual.square().sum((-1,-2))-weights*trace
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    return torch.linalg.qr(theta.detach()).Q.numpy().reshape(3,len(starts),len(a),2)


def prediction(a,basis,xtrain,initial,t,q):
    eig,vec = np.linalg.eigh(basis.T@a@basis)
    modes = basis@vec
    flat = xtrain.reshape(-1,len(a))
    readout = np.linalg.lstsq(flat@modes,flat,rcond=1e-12)[0]
    return ((initial@modes)[:,None,:]*response(t,eig,q))@readout


def run_one(seed,q,enumerate_pairs=False):
    rng = np.random.default_rng(seed)
    v = np.linalg.qr(rng.normal(size=(6,6)))[0]
    a = (v*EIG)@v.T
    t = np.linspace(0,8,161)
    train_t = np.linspace(0,2,101)
    def data(n,grid):
        coefficients = rng.normal(size=(n,6))
        return (coefficients[:,None,:]*response(grid,EIG,q))@v.T
    x,val,test = data(64,train_t),data(32,t),data(128,t)
    est = fit_generator(x,train_t,q)
    starts = rng.normal(size=(3,6,2))
    if enumerate_pairs:
        eigenvectors = np.linalg.eigh(est)[1]
        options = [[eigenvectors[:,pair] for pair in combinations(range(6),2)]]
        methods = ['validation_pairs']
    else:
        options = list(optimize(est,starts))
        options += [[np.linalg.eigh(est)[1][:,-2:]],[v[:,:2]]]
        methods = METHODS
    far,near = t>=4,(t>0)&(t<=1)
    rows = []
    for method,candidates in zip(methods,options):
        matrix = a if method=='oracle' else est
        def score(b):
            errors = prediction(matrix,b,x,val[:,0],t,q)[:,far]-val[:,far]
            return np.mean(errors**2)
        scores = [score(b) for b in candidates]
        b = candidates[np.argmin(scores)]
        err = prediction(matrix,b,x,test[:,0],t,q)-test
        vals = np.linalg.eigvalsh(b.T@matrix@b)[::-1]
        residual = a@b-b@(b.T@a@b)
        rows.append(dict(seed=seed,q=q,method=method,val_mse=min(scores),
                         angle_deg=np.rad2deg(max(subspace_angles(v[:,:2],b))),
                         eig_max_error=max(abs(vals-EIG[:2])),lambda1=vals[0],lambda2=vals[1],
                         closure=np.linalg.norm(residual)/np.linalg.norm(a@b),
                         early=np.mean(err[:,near]**2),late=np.mean(err[:,far]**2),
                         fast_output=np.mean((err[:,far]@v[:,-2:])**2),
                         generator_error=np.linalg.norm(est-a)/np.linalg.norm(a)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results'/'spectral-trial')
    p.add_argument('--enumerate-pairs',action='store_true')
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    start = monotonic()
    with (out/'scores.csv').open('w',buffering=1) as f:
        count = 0
        for q in [.8,1.]:
            for seed in SEEDS:
                rows = run_one(seed,q,args.enumerate_pairs)
                if count==0:
                    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                count += 1
                elapsed = monotonic()-start
                line = f'{count}/48 q={q} seed={seed} elapsed={elapsed:.1f}s ETA={elapsed*(48/count-1):.1f}s'
                with (out/'progress.log').open('a') as log:
                    log.write(line+'\n')
                print(line,flush=True)


if __name__ == '__main__':
    main()
