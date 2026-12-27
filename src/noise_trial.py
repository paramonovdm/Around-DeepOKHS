"""Paired perturbations of fixed forecasts. Percent units refer to clean train SD."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from noise_fit import (CASES,DEFAULT,DeepOKHS,FIT_LEVELS,JOBS,LEVELS,ROOT,inputs,
                       parallel,rng_for,run_dir)
from stability_check import operators
from bench_score import write


def paired(rng,shape,n=16):
    a = rng.normal(size=(n,)+shape)
    return np.concatenate([a,-a])


def noise_arrays(x,scale,train,case,seed):
    z = paired(rng_for(case,seed,1),x.shape)
    yield 'all',z
    first = np.zeros_like(z)
    first[:,:,0] = z[:,:,0]
    yield 'first',first
    yield 'later',z-first
    yield 'bias',np.broadcast_to(z[:,:,:1],z.shape)
    corr = z.copy()
    for j in range(1,x.shape[1]):
        corr[:,:,j] = .9*corr[:,:,j-1]+np.sqrt(.19)*z[:,:,j]
    yield 'ar90',corr
    yield 'multiplicative',z*x/np.sqrt(np.mean(train**2,axis=(0,1)))
    spike = np.zeros_like(z)
    idx = rng_for(case,seed,2).integers(x.shape[1],size=z.shape[:2])
    idx[len(idx)//2:] = idx[:len(idx)//2]
    np.put_along_axis(spike,idx[:,:,None,None],z[:,:,:1]*np.sqrt(x.shape[1]),axis=2)
    yield 'spike',spike


class Predictor:
    """Cache the time-dependent part and solve all observation corrections together."""
    def __init__(self,model,t):
        self.model = model
        self.h,self.g,self.k,self.r,self.lam = operators(model,t)

    @torch.no_grad()
    def __call__(self,x):
        net = self.model.model
        a = x.reshape(-1,*x.shape[-2:])
        p = (net.encode(torch.from_numpy(np.ascontiguousarray(a[:,0])))@net.initial_map).numpy()
        amps = p+(a.reshape(len(a),-1)-p@self.h.T)@self.k.T
        return (amps@self.g.reshape(-1,len(self.r)).T).reshape(*x.shape[:-2],*self.g.shape[:2])

    def later(self,scale):
        d = len(scale)
        w = (self.g@self.k[:,d:])*np.tile(scale,self.model.known-1)/scale[:,None]
        return np.sum(w*w)/np.prod(w.shape[:2])


def metrics(p,base,y,scale):
    # p: [draw, start, time, state]. Both errors refer to the same clean target.
    if p.ndim!=4 or p.shape[1:]!=base.shape or base.shape!=y.shape:
        raise ValueError('Incompatible targets')
    if not np.isfinite(p).all():
        raise ArithmeticError('Nonfinite outcome')
    delta = ((p-base)/scale)**2
    err = ((p-y)/scale)**2
    rms = np.sqrt(delta.mean((2,3)))
    total = np.sqrt(err.mean((2,3)))
    by_t = np.sqrt(err.mean((0,1,3)))
    out = dict(rmse=100*np.sqrt(err.mean()),shift=100*np.sqrt(delta.mean()),
               p95_shift=100*np.quantile(rms,.95),median_shift=100*np.median(rms),
               over10=100*np.mean(rms>.1),bad=100*np.mean(total>1),
               native_mse=np.mean((p-y)**2),last=100*np.sqrt(err[:,:,-1].mean()),
               good_steps=int(np.argmax(by_t>.1)) if np.any(by_t>.1) else len(by_t))
    return out,delta.mean((0,2,3)),err.mean((0,2,3))


def clean_data(case,seed):
    x,_,t = inputs(case,seed)
    y = np.load(ROOT/'results'/'joint'/case/str(seed)/'fresh.npz')['truth']
    return x,t,y,x.std((0,1))


def archive(case,seed):
    return DeepOKHS.load(ROOT/'results'/'ready'/'models'/f'{case}-{seed}.pt')


def evaluate(job):
    case,seed,group,root = job
    torch.set_num_threads(1)
    train,t,y,scale = clean_data(case,seed)
    cut = int(np.sum(t<=CASES[case][1]+1e-12))
    rows,stored = [],{}
    for level in (FIT_LEVELS if group=='history' else (0.,)):
        model = (archive(case,seed) if group=='archive' else
                 DeepOKHS.load(run_dir(root,case,seed,group,level)/'model.pt'))
        m = model.known
        x,target = y[:,:m],y[:,cut:]
        sim = Predictor(model,t)
        base = sim(x)[:,cut-m:]
        np.testing.assert_allclose(base,model.predict(x)[:,cut-m:],atol=1e-7,rtol=1e-6)
        stored[f'base_{level:g}'] = base
        if group=='archive':
            simfactor = sim.later(scale)
            draws = noise_arrays(x,scale,train,case,seed)
        else:
            simfactor = None
            # Same errors as in the archive, even when only x0 is provided.
            draws = [('all',paired(rng_for(case,seed,1),y[:,:cut].shape)[:,:,:m])]
        for kind,z in draws:
            levels = LEVELS if kind in ('all','first','later') else (1.,5.)
            for pct in levels:
                if pct:
                    p = sim(x+z*(pct/100)*scale)[:,:,cut-m:]
                else:
                    p = base[None]
                row,ds,es = metrics(p,base,target,scale)
                if kind=='later':
                    row['theory_shift'] = pct*np.sqrt(simfactor)
                else:
                    row['theory_shift'] = ''
                rows.append(dict(case=case,seed=seed,group=group,train=level,kind=kind,
                                 pct=pct,known=m,n=len(y),draws=len(p),**row))
                if kind=='all':
                    stored[f'errors_{level:g}_{pct:g}'] = np.stack([ds,es])
                    if pct in (0.,.1,1.,5.,20.):
                        stored[f'time_{level:g}_{pct:g}'] = np.stack([
                          np.mean(((p-u)/scale)**2,axis=(0,1,3)) for u in (base,target)])
    dest = root/'draws'/f'{group}-{case}-{seed}'
    np.savez_compressed(dest,**stored)
    write(dest.with_suffix('.csv'),rows)
    return rows


def launch(root,groups,workers):
    (root/'draws').mkdir(parents=True,exist_ok=True)
    for group in groups:
        results = parallel(evaluate,[(c,s,group,root) for c,s in JOBS],workers)
        write(root/f'{group}.csv',[r for pack in results for r in pack])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=['archive','history','single'])
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    launch(args.root,args.groups,args.workers)
