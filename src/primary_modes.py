"""Truncate one fitted generator to real spectral blocks of total size two or four."""
import argparse
from itertools import combinations
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from primary_fit import DEFAULT, STEP, DeepOKHS, cases, parallel, sample
from primary_score import mse, write


@torch.no_grad()
def contributions(model,x,t):
    m = model.model
    assert model.known==1 and m.q==1
    prior = m.encode(torch.from_numpy(x))@m.initial_map
    d = m.readout.T
    reg = m.anchor*torch.linalg.matrix_norm(d,2).square().clamp_min(1.)
    amp = prior+torch.linalg.solve(d.T@d+reg*torch.eye(len(m.matrix),dtype=d.dtype),
                                  d.T@(torch.from_numpy(x)-prior@d.T).T).T
    eig,v = np.linalg.eig(m.matrix.numpy())
    a,b = amp.numpy()@v, np.linalg.solve(v,m.readout.numpy())
    keep = eig.imag>=0
    costs = 1+(eig[keep].imag>0).astype(int)
    terms = np.einsum('bi,ti,ij->bitj',a[:,keep],np.exp(t[:,None]*eig[keep]),b[keep])
    return terms.real*costs[None,:,None,None],costs


def options(costs,r):
    ids = [s for count in range(1,r+1) for s in combinations(range(len(costs)),count)
           if sum(costs[j] for j in s)==r]
    if not ids:
        raise ValueError('No invariant subset of this rank')
    mask = np.zeros((len(ids),len(costs)))
    for i,s in enumerate(ids):
        mask[i,list(s)] = 1
    return mask


def choices(terms,mask,train_count):
    flat = terms.reshape(*terms.shape[:2],-1)
    gram = flat@flat.swapaxes(1,2)
    removed = 1-mask
    def best(g):
        return np.argmin((removed@g*removed).sum(axis=-1),axis=-1)
    shared = best(gram[:train_count].mean(axis=0))
    return mask[shared],np.stack([mask[best(g)] for g in gram[train_count:]])


def compare(job):
    group,case,seed,root = job
    torch.set_num_threads(1)
    folder = root/'runs'/f'{case}-{seed}'
    x = sample(root,case,seed)
    m = DeepOKHS.load(folder/'fit'/'model.pt')
    with np.load(folder/'norm.npz') as f:
        mu,std = f['mu'],f['std']
    name = case if group=='ham' else f"{case.split('_')[0]}_{seed}"
    data = np.load(root/'input'/f'{name}.npz')
    splits = ['test'] if group=='ham' else ['id','ood']
    ys = [data[s] for s in splits]
    starts = np.concatenate([x[:,0]]+[z[:,0] for z in ys])
    t = STEP*np.arange(1,ys[0].shape[1])
    tick = monotonic()
    terms,cost = contributions(m,(starts-mu)/std,t)
    compute = monotonic()-tick
    rows,archive = [],dict(cost=cost)
    with np.load(folder/'forecast.npz') as f:
        full = np.concatenate([f[s+'_Deep'] for s in splits])
    np.testing.assert_allclose(terms[len(x):].sum(1)*std+mu,full,rtol=1e-5,atol=1e-6)
    for rank in (2,4):
        mask = options(cost,rank)
        tick = monotonic()
        shared,individual = choices(terms,mask,len(x))
        elapsed = monotonic()-tick
        for kind,select in [('shared',shared),('individual',individual)]:
            archive[kind+str(rank)] = select
            pred = (terms[len(x):]*select[...,None,None]).sum(1)*std+mu
            for s,y,p in zip(splits,ys,np.split(pred,len(splits))):
                for h in ((10,50,200) if group=='ham' else (10,39)):
                    val = mse(y[:,1:h+1],p[:,:h])
                    rows.append(dict(case=case,seed=seed,split=s,h=h,rank=rank,choice=kind,
                                     mse=val,candidates=len(mask),failed=int(not np.isfinite(val)),
                                     expansion_seconds=compute,selection_seconds=elapsed))
    np.savez_compressed(folder/'selection.npz',**archive)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    args = p.parse_args()
    jobs = [(g,c,s,args.root) for g in ('ham','dojo') for c,s in cases(g)]
    write(args.root/'modes.csv',[r for pack in parallel(compare,jobs,3) for r in pack])
