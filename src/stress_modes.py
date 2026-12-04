"""Two additional stress tests, independently sampled initial conditions."""
import argparse
import csv
from pathlib import Path
import numpy as np
from cheap_modes import design,decoder,greedy,pair_moments,representative_times,select_sampled_pair
from modal_pool import ROOT

def run(seed,case):
    rng=np.random.default_rng(seed)
    t=np.linspace(4.,8.1,42)
    if case=='cancellation':
        eig=np.array([-.30,-.302,-.25,-.4,-.8,-1.3,-1.6,-2.])
        a=rng.normal(size=(384,len(eig)))
        signal=rng.normal(size=len(a))
        a[:,1]=a[:,0]+.045*signal
        a[:,2]=signal+.15*rng.normal(size=len(a))
        z=a[:,None]*np.exp(t[:,None]*eig)
        y=(z[...,0]-z[...,1])[...,None]
    else:
        # The middle of each of three equal bins is spaced 1.4 units apart.
        # Two frequencies differing by 2*pi/1.4 alias on this sampling grid.
        freq=np.array([.8,.8+2*np.pi/1.4,.8+4*np.pi/1.4])
        eig=-.15+1j*np.concatenate([freq,-freq])
        a=rng.normal(size=384)+1j*rng.normal(size=384)
        a=np.stack([a+.04*(rng.normal(size=384)+1j*rng.normal(size=384)) for _ in freq],axis=1)
        a=np.concatenate([a,a.conj()],axis=1)
        z=a[:,None]*np.exp(t[:,None]*eig)
        y=(.65*z[...,0].real+.35*z[...,1].real)[...,None]
    # The selector receives only its specified labels. Test targets only score results.
    result=[]
    for label,n,fn in [('greedy3',3,greedy),('pairs3',3,pair_moments),
                       ('pairs9',9,pair_moments),('pairs_full',len(t),pair_moments)]:
        bins=np.array_split(np.arange(len(t)),n)
        idx=[b[len(b)//2] for b in bins]
        w=np.sqrt([len(b)/len(t) for b in bins])[None,:,None]
        train=z[:96,idx]*w
        target=y[:96,idx]*w
        ids=fn(eig,train,target)
        c=decoder(design(train,ids,eig),target)
        pred=design(z[96:],ids,eig)@c
        result.append(dict(case=case,seed=seed,rule=label,ids=str(tuple(map(int,ids))),
                           nmse=np.mean((pred-y[96:])**2)/np.mean(y[96:]**2)))
    flow=np.exp(t[:,None]*eig)
    idx,w=representative_times(flow)
    ids,c=select_sampled_pair(eig,a[:96],flow[idx],y[:96,idx],w)
    pred=design(z[96:],ids,eig)@c
    result.append(dict(case=case,seed=seed,rule='adaptive',ids=str(tuple(map(int,ids))),
                       nmse=np.mean((pred-y[96:])**2)/np.mean(y[96:]**2)))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results'/'cheap-modes'/'stress.csv')
    args=p.parse_args()
    with args.output.open('x') as f:
        writer=None
        for case in ['cancellation','aliasing']:
            for seed in range(21300,21324):
                rows=run(seed,case)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
