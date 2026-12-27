"""Paired noise levels. Only training and validation data enter the fit."""
import argparse
import contextlib
from pathlib import Path
import numpy as np
import torch
from joint_trial import inputs, JOBS, CASES, Q, ROOT
from deep_okhs import DeepOKHS
from selected_trial import parallel

DEFAULT = ROOT/'results'/'noise'
LEVELS = (0., .001, .01, .1, 1., 5., 10., 20.)  # percent
FIT_LEVELS = (0., .1, 1., 5., 20.)


def rng_for(case,seed,stream):
    return np.random.default_rng([2601,list(CASES).index(case),seed,stream])


def training(case,seed,pct):
    x,v,t = inputs(case,seed)
    scale = x.std(axis=(0,1))
    rng = rng_for(case,seed,0)
    return (x+rng.normal(size=x.shape)*scale*(pct/100),
            v+rng.normal(size=v.shape)*scale*(pct/100),t,scale)


def run_dir(root,case,seed,mode,pct):
    return root/'fits'/f'{case}-{seed}-{mode}-{pct:g}'


def fit(job):
    case,seed,mode,pct,root = job
    torch.set_num_threads(1)
    folder = run_dir(root,case,seed,mode,pct)
    if (folder/'fit.json').exists():
        return
    x,v,t,_ = training(case,seed,pct)
    known = 1 if mode=='single' else int(np.sum(t<=CASES[case][1]+1e-12))
    with (root/'logs'/f'{folder.name}.log').open('w') as f,contextlib.redirect_stdout(f):
        DeepOKHS.fit(x,v,t,known,folder,q=Q,seed=seed)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=6)
    args = p.parse_args()
    (args.root/'logs').mkdir(exist_ok=True,parents=True)
    parallel(fit,[(c,s,m,l,args.root) for m,l in [('single',0.)]+[('history',a) for a in FIT_LEVELS]
                  for c,s in JOBS],args.workers)
