"""Follow-up comparison on new draws and one-point inputs. No test-set tuning."""
import argparse
import json
from time import monotonic
from pathlib import Path

import numpy as np
import torch

from dynamics import trajectories
from noise_comparison import (CASES, DATA, JOBS, OUT, Q, STEP, DeepOKHS, archive,
                              direct, inputs, paired, sample, summarize, write)


def fractional(case,seed):
    a,b,t=inputs(case,seed)
    model=archive(case,seed)
    m=model.known
    predictor,info=direct(a,b,m,True)
    _,_,low,high=CASES[case]
    rng=np.random.default_rng([27122026,seed,list(CASES).index(case)])
    starts=rng.uniform(low,high,(512,len(low)))
    y=trajectories(case,starts,t,Q,4)
    z=paired(rng,y[:,:m].shape,8)
    return compare(case,seed,'fresh512',model.predict,predictor,y,m,z,a.std((0,1))),info


def ordinary(case,seed):
    a=sample(DATA,case,seed)
    n=int(.8*len(a))
    krr,info=direct(a[:n],a[n:],1,True)
    folder=DATA/'runs'/f'{case}-{seed}'
    net=DeepOKHS.load(folder/'fit/model.pt')
    with np.load(folder/'norm.npz') as f:
        mu,sd=f['mu'],f['std']
    t=np.arange(a.shape[1])*STEP
    def deep(x):
        return mu+sd*net.predict((x-mu)/sd,time=t)
    dojo='_' in case
    name=case.split('_')[0]+f'_{seed}' if dojo else case
    rows=[]
    for slot,split in enumerate(('id','ood') if dojo else ('test',)):
        y=np.load(DATA/'input'/f'{name}.npz')[split][:,:len(t)]
        index=sum((i+1)*ord(c) for i,c in enumerate(case))
        z=paired(np.random.default_rng([9203,index,slot,seed]),y[:,0].shape)[:,:,None]
        rows+=compare(case,seed,split,deep,krr,y,1,z,sd)
    return rows,info


def compare(case,seed,split,deep,krr,y,m,z,sd):
    x,target=y[:,:m],y[:,m:]
    rows=[]
    for key,f in [('joint',deep),('RBF',krr)]:
        clean=f(x)
        for level in [0.,1.,5.]:
            p=(f((x+z*sd*(level/100)).reshape(-1,m,len(sd))).reshape(-1,*target.shape)
               if level else clean[None])
            vals,_=summarize(p,clean,target,sd)
            rows.append(dict(case=case,seed=seed,split=split,known=m,h=len(y[0])-m,
                             n=len(y),method=key,pct=level,**vals))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    torch.set_num_threads(1)
    start=monotonic()
    extra=[(n,s) for n in ('spring','pendulum','double','lds_256','lorenz_256','lv_256') for s in [41,53,67]]
    jobs=[('fresh',*j) for j in JOBS]+[('single',*j) for j in extra]
    rows=[]
    params={}
    args.out.mkdir(exist_ok=True,parents=True)
    for i,(kind,case,seed) in enumerate(jobs,1):
        block,info=(fractional if kind=='fresh' else ordinary)(case,seed)
        params[f'{kind}-{case}-{seed}']=info
        rows+=block
        write(args.out/'confirmation.csv',rows)
        dt=monotonic()-start
        print(f'{i}/{len(jobs)} {case} {seed} {dt:.1f}s ETA {dt*(len(jobs)/i-1):.1f}s',flush=True)
    (args.out/'confirmation.json').write_text(json.dumps(params,indent=2))
