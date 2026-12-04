"""Compare every real rank-two spectral subspace of a supplied finite dictionary."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from pymittagleffler import mittag_leffler
from calibrate import source, raw_features
from dynamics import CASES, trajectories
from run import Model, ROOT

ADDED = ('heat5','damped_pair','cubic_sensor','fast_energy','balanced_energy')
POOL = (*CASES,*ADDED)


def exact_setup(case):
    if case == 'heat5':
        matrix = np.diag([-2.]*5)+np.diag(np.ones(4),1)+np.diag(np.ones(4),-1)
        return matrix,.8
    if case == 'damped_pair':
        return np.array([[-.18,1.3,0,0],[-1.3,-.18,0,0],[0,0,-.9,0],[0,0,0,-2.4]]),1.
    return np.diag([-.2,-.45,-1.2,-2.5]),.8


def factors(t,eig,q):
    arg = t[:,None]**q*eig
    return np.exp(arg) if q==1 else mittag_leffler(arg,q,1)


def known_data(case,seed):
    rng = np.random.default_rng(seed)
    a,q = exact_setup(case)
    t = np.linspace(0,8,81)
    eig,v = np.linalg.eig(a)
    transfer = np.einsum('ij,tj,jk->tik',v,factors(t,eig,q),np.linalg.inv(v)).real
    initial = rng.normal(size=(272,len(a)))
    if case=='fast_energy':
        initial[:,2:] *= 80
    z = np.einsum('bi,tij->btj',initial,transfer)
    x = z.copy()
    if case=='cubic_sensor':
        x[...,0] += 1.2*z[...,2]**3
        x[...,1] -= 1.2*z[...,3]**3
        x = x@np.linalg.qr(rng.normal(size=(4,4)))[0]
    return a,q,t,2.,4.,np.split(x,[96,144]),np.split(z,[96,144])


@torch.no_grad()
def learned_data(case,seed):
    path = source(case,seed)
    with np.load(path/'data.npz') as f:
        train,t = f['train'],f['time']
    end,cut,lo,hi = CASES[case]
    rng = np.random.default_rng(seed+720000)
    x = trajectories(case,rng.uniform(lo,hi,(176,len(lo))),t,.8,4)
    datasets = [train,*np.split(x,[48])]
    model = Model(len(lo),6,24).double().eval()
    model.load_state_dict(torch.load(path/'best.pt',weights_only=True))
    with np.load(ROOT/'results'/'calibration'/case/f'seed-{seed}'/'calibration.npz') as f:
        spec = dict(f)
    spec['degree'] = int(spec['degree'])
    z = [raw_features(batch,model,spec)@spec['basis'] for batch in datasets]
    return spec['matrix'],.8,t,cut,(cut+end)/2,datasets,z


def choices(eig):
    real = np.flatnonzero(eig.imag==0)
    for i,j in combinations(real,2):
        yield (i,j)
    for i in np.flatnonzero(eig.imag>0):
        yield (i,)


def coordinates(values,indices):
    if len(indices)==1:
        v = values[...,indices[0]]
        return np.stack([v.real,v.imag],axis=-1)
    return values[...,list(indices)].real


def compare(case,seed):
    a,q,t,cut,late,x,z = (known_data if case in ADDED else learned_data)(case,seed)
    eig,v = np.linalg.eig(a)
    measured = [batch@v for batch in z]
    # A modal coordinate is a right eigenvector of the row-dynamics matrix.
    flow = factors(t,eig,q)
    propagated = [batch[:,:1]*flow for batch in measured[1:]]
    train_mask,far = t<=cut+1e-10,t>=late-1e-10
    rows = []
    for ids in choices(eig):
        obs = coordinates(measured[0][:,train_mask],ids).reshape(-1,2)
        c,_,rank,_ = np.linalg.lstsq(obs,x[0][:,train_mask].reshape(-1,x[0].shape[-1]),rcond=1e-10)
        if rank!=2:
            continue
        lambdas = eig[list(ids)] if len(ids)==2 else np.array([eig[ids[0]],eig[ids[0]].conjugate()])
        row = dict(case=case,seed=seed,pair='-'.join(map(str,ids)),
                   lambda1=str(lambdas[0]),lambda2=str(lambdas[1]),trace=lambdas.real.sum())
        for k,split in enumerate(['val','test'],1):
            rec = coordinates(measured[k],ids)@c
            pred = coordinates(propagated[k-1],ids)@c
            row[split+'_rec'] = np.mean((rec[:,0]-x[k][:,0])**2)
            row[split+'_late_rec'] = np.mean((rec[:,far]-x[k][:,far])**2)
            row[split+'_pred'] = np.mean((pred[:,far]-x[k][:,far])**2)
            if case in ADDED:
                np.testing.assert_allclose(rec,pred,atol=1e-10,rtol=1e-9)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results'/'modal-pool')
    p.add_argument('--systems',nargs='+',choices=POOL,default=POOL)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    start = monotonic()
    with (out/'subspaces.csv').open('w',buffering=1) as f:
        writer = None
        for case in args.systems:
            for seed in (range(18100,18116) if case in ADDED else [41,53,67]):
                rows = compare(case,seed)
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
            print(case,round(monotonic()-start,1),'seconds elapsed',flush=True)


if __name__=='__main__':
    main()
