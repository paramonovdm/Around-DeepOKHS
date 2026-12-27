"""One-factor checks of discretization, SVD cutoffs, quadrature and regularization."""
import argparse
from contextlib import ExitStack, redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import deep_okhs
import run
import joint_okhs
from operators import quadrature
from calibrate import search
from noise_trial import Predictor,clean_data,paired,write
from noise_fit import (DEFAULT,JOBS,CASES,DeepOKHS,inputs,parallel,run_dir,rng_for,Q)

VARIANTS = ('base','half_grid','quad_half','quad_double','svd_1e-5','svd_1e-9',
            'anchor_0.01','anchor_100')


def fit_variant(case,seed,variant,root):
    if variant=='base' or variant.startswith('anchor'):
        model = DeepOKHS.load(run_dir(root,case,seed,'history',0.)/'model.pt')
        if variant.startswith('anchor'):
            model.model.anchor *= float(variant.split('_')[1])
        return model
    folder = run_dir(root,case,seed,variant,0.)
    if (folder/'fit.json').exists():
        return DeepOKHS.load(folder/'model.pt')
    a,b,t = inputs(case,seed)
    if variant=='half_grid':
        a,b,t = a[:,::2],b[:,::2],t[::2]
    cut = int(np.sum(t<=CASES[case][1]+1e-12))
    # Each worker is a separate process. Leave the main implementation unchanged.
    with ExitStack() as stack:
        if variant.startswith('quad'):
            factor = .5 if variant=='quad_half' else 2
            def changed(x,t,ends,q,order,device):
                return quadrature(x,t,ends,q,int(factor*order),device)
            for module in (run,deep_okhs,joint_okhs):
                stack.enter_context(patch.object(module,'quadrature',changed))
        if variant.startswith('svd'):
            tol = float(variant.split('_')[1])
            stack.enter_context(patch.object(deep_okhs,'search',partial(search,svd_rtol=tol)))
        f = stack.enter_context((root/'logs'/f'{folder.name}.log').open('w'))
        stack.enter_context(redirect_stdout(f))
        return DeepOKHS.fit(a,b,t,cut,folder,q=Q,seed=seed)


def one(job):
    case,seed,variant,root = job
    torch.set_num_threads(1)
    model = fit_variant(*job)
    _,t,y,scale = clean_data(case,seed)
    cut = int(np.sum(t<=CASES[case][1]+1e-12))
    x = y[:,:cut]
    # Exactly the same physical times for all errors, including the coarser grid.
    step = 2 if variant=='half_grid' else 1
    sim = Predictor(model,t[::step])
    p = sim(x[:,::step])[:,2//step-1::2//step]
    target = y[:,cut+1::2]
    ref = np.load(root/'draws'/f'history-{case}-{seed}.npz')['base_0'][:,1::2]
    obs = x+paired(rng_for(case,seed,1),x.shape)*scale*.01
    noisy = sim(obs[:,:,::step])[:,:,2//step-1::2//step]
    def error(a,b):
        return 100*np.sqrt(np.mean(((a-b)/scale)**2))
    return dict(case=case,seed=seed,variant=variant,known=model.known,
                rank=len(sim.r),degree=model.model.spec['degree'],anchor=model.model.anchor,
                clean=error(p,target),noisy=error(noisy,target),shift=error(p,noisy),difference=error(p,ref))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=5)
    args = p.parse_args()
    jobs = [(case,s,v,args.root) for v in VARIANTS for case,s in JOBS]
    write(args.root/'numerics.csv',parallel(one,jobs,args.workers))
