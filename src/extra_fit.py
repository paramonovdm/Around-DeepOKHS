"""Adapters for two additional public forecasting tasks. DeepOKHS is unchanged."""
import argparse
import contextlib
import csv
from pathlib import Path
import traceback

import numpy as np
import torch
from bench_fit import STEP, SEEDS, KNOWN, BLOCK, DeepOKHS, ROOT, forecast
from selected_trial import parallel

DEFAULT = ROOT/'results'/'external'
M4_IDS = tuple(f'H{i}' for i in range(1,415))
ETT = ('ETTh1','ETTh2')
HORIZONS = (96,192,336,720)
TRAIN, VALID, END = 8640,11520,14400
LOOKBACK = 96


def hourly(path):
    rows = {}
    with path.open(encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            key = row[0]
            if key in rows:
                raise ValueError('Duplicate series')
            numbers = row[1:]
            while numbers and numbers[-1] in ('','NA'):
                numbers.pop()
            values = np.asarray(numbers,dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(key)
            rows[key] = values
    if set(rows)!=set(M4_IDS):
        raise ValueError('Expected 414 M4 Hourly series')
    return rows


def ett_data(path):
    x = np.loadtxt(path,delimiter=',',skiprows=1,usecols=range(1,8),max_rows=END)
    if x.shape!=(END,7) or not np.isfinite(x).all():
        raise ValueError('Incomplete ETTh data')
    return x


def sample(x,n,known):
    length = known+BLOCK
    if len(x)<length:
        raise ValueError('Window longer than segment')
    idx = np.linspace(0,len(x)-length,n).round().astype(int)
    return x[idx[:,None]+np.arange(length)]


def m4_inputs(x):
    if x.shape not in ((960,),(700,)):
        raise ValueError('Expected a training history from M4 Hourly')
    cut = int(.8*len(x))
    mu,sd = x[:cut].mean(),x[:cut].std()
    if sd<=0:
        raise ValueError('Constant history')
    z = (x-mu)/sd
    def embed(a):
        return np.lib.stride_tricks.sliding_window_view(a,6)[:,::-1].copy()
    a,b = embed(z[:cut]),embed(z[cut:])
    return sample(a,32,KNOWN),sample(b,12,KNOWN),b[-KNOWN:][None],mu,sd


def ett_inputs(past):
    if past.shape!=(VALID,7):
        raise ValueError('Only train and validation are allowed here')
    mu,sd = past[:TRAIN].mean(0),past[:TRAIN].std(0)
    z = (past-mu)/sd
    _,sv,vt = np.linalg.svd(z[:TRAIN],full_matrices=False)
    basis = vt[:6].T
    return (sample(z[:TRAIN]@basis,32,LOOKBACK),sample(z[TRAIN:]@basis,12,LOOKBACK),
            mu,sd,basis,np.sum(sv[:6]**2)/np.sum(sv**2))


def fit(job):
    name,seed,root = job
    torch.set_num_threads(1)
    folder = root/'runs'/name/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    result = folder/'output.npz'
    if result.exists():
        return
    x = np.load(root/'past'/(name+'.npy'))
    if name in ETT:
        a,b,mu,sd,basis,ratio = ett_inputs(x)
        known = LOOKBACK
    else:
        a,b,last,mu,sd = m4_inputs(x)
        known = KNOWN
    with (folder/'run.log').open('a',buffering=1) as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        try:
            dest = folder/'fit'
            if not (dest/'model.pt').exists():
                if dest.exists():
                    dest.rename(folder/f'incomplete-{len(list(folder.glob("incomplete-*")))}')
                DeepOKHS.fit(a,b,np.arange(known+BLOCK)*STEP,known,dest,q=1.,seed=seed)
            d = dict(mu=mu,sd=sd)
            if name in ETT:
                d.update(basis=basis,variance=ratio)
            else:
                model = DeepOKHS.load(dest/'model.pt')
                d['prediction'] = forecast(model,last,48)[0,:,0]*sd+mu
                if not np.isfinite(d['prediction']).all():
                    raise ArithmeticError(name)
            np.savez_compressed(result,**d)
        except Exception:
            traceback.print_exc()
            raise


def prepare(root):
    folder = root/'past'
    folder.mkdir(exist_ok=True)
    for name,x in hourly(root/'input'/'Hourly-train.csv').items():
        np.save(folder/(name+'.npy'),x)
    for name in ETT:
        np.save(folder/(name+'.npy'),ett_data(root/'input'/(name+'.csv'))[:VALID])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=6)
    args = p.parse_args()
    prepare(args.root)
    jobs = [(name,seed,args.root) for seed in SEEDS for name in ETT]
    jobs.extend((name,SEEDS[0],args.root) for name in M4_IDS)
    parallel(fit,jobs,args.workers)
