"""DeepKoopman splits and pretraining, using the published input files."""
import argparse
import contextlib
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from run import ROOT, Model, ResidualMap, train_encoder, json_file
from selected_trial import parallel

DEFAULT = ROOT/'results'/'papers'
# file count, snapshots, spacing, state dimension, number of test starts, prediction weight, weighted loss
CASES = {'DiscreteSpectrumExample':(1,51,.02,2,500,.1,4.6744e-8),
         'Pendulum':(3,51,.02,2,500,.001,2.8859e-8),
         'FluidFlowOnAttractor':(3,121,.05,3,5000,.1,2.3114e-7),
         'FluidFlowBox':(4,101,.01,3,5000,.1,9.3035e-7)}
SEED = 41


def read_split(root,name,split):
    count,n,dt,dim,test,_,_ = CASES[name]
    tags = [f'train{i+1}' for i in range(count)] if split=='train' else [split]
    parts = []
    for tag in tags:
        f = root/'input'/'koopman'/f'{name}_{tag}_x.csv'
        arr = np.loadtxt(f,delimiter=',').reshape(-1,n,dim)
        expected = {'train':3500 if test==500 else 5000,'val':1000 if test==500 else 5000,'test':test}[split]
        if len(arr)!=expected or not np.isfinite(arr).all():
            raise ValueError(f)
        parts.append(arr)
    return np.concatenate(parts) if len(parts)>1 else parts[0]


def grid(name):
    return np.arange(CASES[name][1])*CASES[name][2]


def pretrain(job):
    name,root = job
    torch.set_num_threads(1)
    folder = root/'dk'/name
    dest = folder/'encoder'
    dest.mkdir(parents=True,exist_ok=True)
    if (folder/'pretrained.npz').exists():
        return
    x,v,t = read_split(root,name,'train'),read_split(root,name,'val'),grid(name)
    args = SimpleNamespace(device='cpu',latent=6,width=24,lr=.002,ends=16,order=12,
                           report=5,refit_w=False,batch=16,epochs=80,q=1.)
    # Limit temporary memory during the global readout fit. Optimisation batches stay at 16.
    original = ResidualMap.forward
    def chunked(self,x):
        if not torch.is_grad_enabled() and x.numel()>300000:
            return torch.cat([original(self,part) for part in x.split(512)])
        return original(self,x)
    dtype = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]), (folder/'encoder.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
        try:
            torch.set_default_dtype(torch.float64)
            torch.random.default_generator.manual_seed(SEED)
            ResidualMap.forward = chunked
            net,deep,_,epoch,score = train_encoder(x,v,t,t==0,args,dest,name,SEED,monotonic())
            _,_,c = deep(v)
            np.savez(folder/'pretrained.npz',epoch=epoch,score=score,readout=c)
            json_file(folder/'config.json',dict(**vars(args),train=list(x.shape),val=list(v.shape),known=1,seed=SEED))
        finally:
            ResidualMap.forward = original
            torch.set_default_dtype(dtype)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    parallel(pretrain,[(k,args.root) for k in reversed(CASES)],args.workers)
