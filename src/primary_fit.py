"""Fit the frozen joint pipeline with no test labels supplied to training."""
import argparse
import contextlib
from pathlib import Path
import numpy as np
import torch
from bench_fit import KNOWN, STEP, windows
from deep_okhs import DeepOKHS
from run import ROOT
from selected_trial import parallel

DEFAULT = ROOT/'results'/'primary'
SEEDS = (41, 53, 67)
BUDGETS = (1, 4, 16, 64, 256)


def cases(group):
    if group == 'mg':
        return [(f'mg{i:02d}', i) for i in range(30)]
    if group in ('ode', 'noise', 'drop'):
        return [(f'{group}{i:02d}', seed) for seed in (SEEDS if group=='ode' else SEEDS[:1])
                for i in range(1,64)]
    if group == 'ham':
        return [(name, seed) for seed in SEEDS for name in ('spring','pendulum','double')]
    if group == 'dojo':
        return [(f'{name}_{n}', seed) for seed in SEEDS
                for n in BUDGETS for name in ('lds','lorenz','lv')]
    raise ValueError(group)


def mg_series(root,i):
    start = int(37.5*i)
    return np.load(root/'input'/'mg_17.npy')[start:start+1501]


def sample(root,case,seed):
    if case.startswith('mg'):
        return mg_series(root,int(case[2:]))[:751,None][None]
    if '_' in case:
        name,n = case.split('_')
        return np.load(root/'input'/f'{name}_{seed}.npz')['train'][:int(n)]
    if case.startswith(('ode','noise','drop')):
        x = np.load(root/'input'/f'ode{case[-2:]}.npz')['train']
        rng = np.random.default_rng(4200+int(case[-2:]))
        if case.startswith('noise'):
            x[:,1:] *= 1+.05*rng.normal(size=x[:,1:].shape)
        if case.startswith('drop'):
            for a,b in ((0,100),(100,150)):
                idx = np.sort(rng.choice(np.arange(a+1,b-1), (b-a)//2, replace=False))
                good = np.setdiff1d(np.arange(a,b),idx)
                for z in x[0].T:
                    z[idx] = np.interp(idx,good,z[good])
        return x
    return np.load(root/'input'/f'{case}.npz')['train']


def prepare(x,case):
    if case.startswith('mg'):
        a,b = x[:,:600],x[:,600:]
    elif case.startswith(('ode','noise','drop')):
        a,b = x[:,:100],x[:,100:]
    elif len(x)==1:
        a,b = np.split(x,2,axis=1)
    else:
        cut = max(1,int(.8*len(x)))
        a,b = x[:cut],x[cut:]
    mu = a.mean(axis=(0,1))
    std = a.std(axis=(0,1)).clip(1e-10)
    a,b = (a-mu)/std,(b-mu)/std
    known = 1
    if case.startswith('mg'):
        def embed(z,n):
            return windows(np.lib.stride_tricks.sliding_window_view(z[0,:,0],6)[:,::-1],n)
        a,b,known = embed(a,32),embed(b,12),KNOWN
    elif case.startswith(('ode','noise','drop')):
        a = a[0,np.linspace(0,50,12).round().astype(int)[:,None]+np.arange(50)]
    return a,b,mu,std,known


def train(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/'runs'/f'{case}-{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'fit'/'fit.json').exists():
        return
    x = sample(root,case,seed)
    a,b,mu,std,known = prepare(x,case)
    np.savez(folder/'norm.npz',mu=mu,std=std)
    with (folder/'train.log').open('w') as f, contextlib.redirect_stdout(f):
        DeepOKHS.fit(a,b,np.arange(a.shape[1])*STEP,known,folder/'fit',q=1.,seed=seed)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('groups',nargs='+')
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--first',action='store_true')
    args = p.parse_args()
    parallel(train,[(case,s,args.root) for group in args.groups for case,s in cases(group)
                    if not args.first or s==41 or group=='mg'],args.workers)
