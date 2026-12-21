"""Paired checks of modal selectors on archived and new initial conditions."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.interpolate import RBFInterpolator
from calibrate import CASES, SEEDS, ROOT, Q, source
from cheap_modes import representative_times, select_sampled_pair
from dynamics import trajectories
from individual_modes import IndividualForecast, errors
from individual_predict import physical_encoder
from mode_utility import Utility, relative_defect

RUNS = {'confirmation':(12100000,128),'repeat':(15100000,128),
        'new':(53100000,1024),'new_repeat':(56100000,1024)}
GRID = (0.,.1,1.,10.,100.,1000.)
METHODS = ('principal','fixed','cheap','modal','selected','energy','discount',
           'tuned_energy','pair_energy','independent','utility','penalized','cubic','oracle')


def history(case,seed,series):
    offset,n = RUNS[series]
    end,cut,lo,hi = CASES[case]
    with np.load(source(case,seed)/'data.npz') as f:
        t = f['time']
    far = t>=(end+cut)/2-1e-10
    with np.load(ROOT/'results'/'calibration'/case/f'seed-{seed}'/'calibration.npz') as f:
        matrix = f['matrix']
    rng = np.random.default_rng(seed+offset)
    starts = rng.uniform(lo,hi,(144+n,len(lo)))
    past = trajectories(case,starts[:144],t,Q,4)
    enc = physical_encoder(case,seed,starts[:96],None)
    x,y = starts[:96],past[:96,far]
    val,vy = starts[96:144],past[96:,far]
    model = IndividualForecast.from_history(matrix,Q,t[far],enc,x,y)
    model.tune(x,y,val,vy)
    defect = relative_defect(model,past[:96],t,Q)
    u = Utility(model,x,y,defect)
    return u,x,y,val,vy,starts[144:],t,far


def fit_controls(u,x,y,val,vy):
    m = u.model
    idx,w = representative_times(m.flow)
    ids,_ = select_sampled_pair(m.eig,m.encode(x)@m.vectors,m.flow[idx],y[:,idx],w)
    cheap = m.pairs.index(ids)
    principal = int(np.argmax([2*m.eig[list(p)].real.mean() for p in m.pairs]))
    risks = errors(m.candidates(val)[0],vy)
    s = u.controls(val)
    def risk(scores):
        return risks[np.arange(len(val)),scores.argmax(axis=1)].mean()
    alpha = min(GRID,key=lambda a:risk(s['energy_score'](a)))
    beta = min(GRID,key=lambda b:risk(s['utility']-b*s['penalty']))
    cubic = RBFInterpolator((x-u.center)/u.scale,y,kernel='cubic',degree=1,smoothing=1e-8)
    return principal,cheap,alpha,beta,cubic


def select(u,params,x0):
    m = u.model
    principal,cheap,alpha,beta,cubic = params
    preds,full = m.candidates(x0)
    s = u.controls(x0)
    indices = dict(principal=np.full(len(x0),principal),cheap=np.full(len(x0),cheap))
    for key,rule in [('fixed','fixed'),('modal','modal'),('selected',m.rule)]:
        indices[key] = m.indices(rule,x0,preds,full)
    for key,a in [('energy',0.),('discount',1.),('tuned_energy',alpha)]:
        indices[key] = s['energy_score'](a).argmax(axis=1)
    for key in ('pair_energy','independent','utility'):
        indices[key] = s[key].argmax(axis=1)
    indices['penalized'] = (s['utility']-beta*s['penalty']).argmax(axis=1)
    guide = cubic((x0-u.center)/u.scale)
    indices['cubic'] = errors(preds,guide).argmin(axis=1)
    # Check the projection identity, allowing for ties at machine precision.
    guide_error = errors(preds,guide)
    np.testing.assert_allclose(guide_error[np.arange(len(x0)),indices['utility']],
                               guide_error.min(axis=1),rtol=1e-7,atol=1e-12)
    return indices,preds


def trial(job):
    case,seed,series,root = job
    torch.set_num_threads(1)
    u,x,y,val,vy,test,t,far = history(case,seed,series)
    params = fit_controls(u,x,y,val,vy)
    indices,preds = select(u,params,test)
    truth = trajectories(case,test,t,Q,4)[:,far]
    losses = errors(preds,truth)
    assert np.isfinite(losses).all()
    indices['oracle'] = losses.argmin(axis=1)
    if series in ('confirmation','repeat'):
        old = ROOT/'results'/'individual-modes'/series/case/f'{seed}.npz'
        with np.load(old) as f:
            np.testing.assert_array_equal(test,f['initial'])
            np.testing.assert_allclose(losses,f['mse'],rtol=1e-7,atol=1e-14)
            for key in ('fixed','modal','selected','oracle'):
                np.testing.assert_array_equal(indices[key],f[key])
    path = root/series/case
    path.mkdir(exist_ok=True,parents=True)
    m = u.model
    pairs = np.array([p if len(p)==2 else (p[0],-1) for p in m.pairs])
    np.savez_compressed(path/f'{seed}.npz',initial=test,mse=losses,pairs=pairs,
                         eig=m.eig,defect=u.defect,times=t[far],**indices)
    np.savez_compressed(path/f'{seed}_model.npz',case=case,seed=seed,initial=x,targets=u.target,
                        times=t[far],pairs=pairs,eig=m.eig,vectors=m.vectors,flow=m.flow,
                        readouts=np.stack(m.readouts),full_readout=m.full_readout,
                        common=m.common,defect=u.defect)
    row = dict(series=series,case=case,seed=seed,candidates=len(m.pairs),n=len(test),
               previous=m.rule,alpha=params[2],beta=params[3])
    for name in METHODS:
        row[name] = losses[np.arange(len(test)),indices[name]].mean()
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'utility')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--series',choices=list(RUNS),nargs='+',default=list(RUNS))
    args = p.parse_args()
    begin = monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for series in args.series:
            folder = args.root/series
            folder.mkdir(exist_ok=True,parents=True)
            jobs = [(c,s,series,args.root) for c in CASES for s in SEEDS]
            with (folder/'scores.csv').open('w',buffering=1) as f:
                for i,row in enumerate(pool.map(trial,jobs),1):
                    if i==1:
                        writer = csv.DictWriter(f,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    n = args.series.index(series)*len(jobs)+i
                    total = len(jobs)*len(args.series)
                    elapsed = monotonic()-begin
                    print(f'{n}/{total} {series} {row["case"]} {row["seed"]} '
                          f'elapsed {elapsed:.1f}s ETA {elapsed*(total/n-1):.1f}s',flush=True)
