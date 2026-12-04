"""Paired audit against the original selector and a post-hoc test ceiling."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from cheap_modes import design, decoder, sparse_window, window_indices, greedy, prefix_energy, pair_moments, representative_times, select_sampled_pair
from select_space import datasets, candidate_scores
from modal_pool import POOL,ADDED,choices,factors,ROOT


def trial(case,seed,offset):
    a,q,t,cut,start,x,z=datasets(case,seed,offset)
    eig,v=np.linalg.eig(a)
    pref=t<=cut+1e-10
    far=t>=start-1e-10
    flow=factors(t[far],eig,q)
    prefix_flow=factors(t[pref],eig,q)
    z0=z[0][:,0]@v
    calib=x[0][:,far]
    train_future=z0[:,None]*flow
    targets=x[2][:,far]
    test_future=(z[2][:,0]@v)[:,None]*flow
    table={}
    def add(name,func):
        tic=perf_counter()
        ids,c=func()
        elapsed=perf_counter()-tic
        table[name]=dict(ids=tuple(ids),c=c,ms=1000*elapsed)
    def full():
        records,_=candidate_scores(eig,v,z[0][:,:1],flow,(x[0][:,:1],calib),1.)
        best=min(records,key=lambda r:r['cv'])
        return best['ids'],best['c']
    add('full_cv',full)
    def short():
        ids=prefix_energy(eig,z0,z[0][:,pref]@v,prefix_flow,x[0][:,pref],flow)
        return ids,decoder(design(z0[:,None]*prefix_flow,ids,eig),x[0][:,pref])
    add('prefix_energy',short)
    for name,starts,proxy in [('persistence_proxy',1,True),('three_times',1,False),('two_starts',2,False)]:
        def reduced():
            times=window_indices(len(flow))
            outputs=(np.repeat(x[0][:,pref][:,-1:],len(times),axis=1) if proxy else calib[:,times])
            f,y=sparse_window(z0,flow,outputs)
            ids=greedy(eig,f,y,starts)
            return ids,decoder(design(f,ids,eig),y)
        add(name,reduced)
    def short_plus_three():
        ids=table['prefix_energy']['ids']
        f,y=sparse_window(z0,flow,calib[:,window_indices(len(flow))])
        return ids,decoder(design(f,ids,eig),y)
    add('prefix_plus_three',short_plus_three)
    table['prefix_plus_three']['ms']+=table['prefix_energy']['ms']
    def correlation_pairs():
        f,y=sparse_window(z0,flow,calib[:,window_indices(len(flow))])
        ids=pair_moments(eig,f,y)
        return ids,decoder(design(f,ids,eig),y)
    add('correlations',correlation_pairs)
    def adaptive():
        idx,w=representative_times(flow)
        return select_sampled_pair(eig,z0,flow[idx],calib[:,idx],w)
    add('adaptive',adaptive)
    idx,_=representative_times(flow)
    # Test evaluation follows all choices. All selectors compared with identical full-window readouts too.
    rows=[]
    for ids in choices(eig):
        c=decoder(design(train_future,ids,eig),calib)
        y=(design(test_future,ids,eig)@c)
        loss=np.mean((targets-y)**2)
        rows.append((ids,loss))
    truth=dict(rows)
    best=min(truth,key=truth.get)
    out=[]
    for name,r in table.items():
        ids=r['ids']
        deploy=np.mean((design(test_future,ids,eig)@r['c']-targets)**2)
        out.append(dict(case=case,seed=seed,rule=name,pair=' '.join(map(str,ids)),oracle=' '.join(map(str,best)),
                    candidates=len(rows),adaptive_times=len(idx),full_times=len(flow),spectrum=' '.join(str(complex(eig[i])) for i in ids),
                    mse=truth[ids],deploy=deploy,minimum=truth[best],ms=r['ms']))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results'/'cheap-modes-repeat')
    p.add_argument('--offset',type=int,default=5800000)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    with (args.output/'scores.csv').open('w',buffering=1) as f:
        writer=None
        for case in POOL:
            for seed in (range(18100,18116) if case in ADDED else [41,53,67]):
                rows=trial(case,seed,args.offset)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
            print(case,flush=True)
