"""Exploratory analysis after the main experiment. Select a common pair on validation only."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from calibrate import Q
from dynamics import trajectories
from joint_trial import inputs
from run import ROOT
from selected_okhs import load_selected, Reference, layout, keep_pair
from selected_trial import tasks


def common_pair(pairs,sets,val_indices):
    contains = (pairs[:,None,:,None]==sets[None,:,None,:]).any(-1).all(-1)
    counts = contains[:,val_indices].sum(1)
    idx = counts.argmax()
    return pairs[idx],contains[idx],int(counts[idx])


@torch.no_grad()
def analyze(root,case,seed):
    folder = root/case/str(seed)/'4'
    model,state = load_selected(folder/'utility'/'weights.pt')
    x,v,t = inputs(case,seed)
    n = state['n']
    proxy = Reference(x,n)
    def candidates(obs):
        known = torch.from_numpy(obs)
        ref = proxy(obs[:,0])
        paths,idx,_,_ = model.run(known,state['times'],'utility',ref)
        return paths[:,:,n:],idx.numpy(),ref
    _,ids,_ = candidates(v[:,:n])
    pairs = layout(model.base.matrix.detach().numpy(),2)[3].numpy()
    pair,mask,count = common_pair(pairs,model.ids.numpy(),ids)
    d = model.matrices()[1].numpy()
    roots = np.linalg.eigvals(d[np.ix_(pair,pair)])
    label = (f'{roots[0].real:.4g} ± {abs(roots[0].imag):.4g}i' if roots[0].imag
             else ', '.join(f'{z.real:.4g}' for z in roots))
    row = dict(case=case,seed=seed,pair=' '.join(map(str,pair)),roots=label,validation=count,
               available=len(mask),remaining=int(mask.sum()))
    keep_pair(model,pair)
    for split in ('new','repeat','archive'):
        with np.load(folder/(split+'.npz')) as f:
            truth = trajectories(case,f['x0'],t,Q,4)
            subset,selected,_ = candidates(truth[:,:n].copy())
            choice = f['ids_utility']
            y = subset[selected,torch.arange(len(choice))].numpy()
            mse = np.mean((y-truth[:,n:])**2,axis=(1,2))
            np.testing.assert_allclose(mse[mask[choice]],f['utility'][mask[choice]],atol=1e-13)
            row[split] = int(mask[choice].sum())
            row[split+'_ratio'] = float(mse.mean()/f['utility'].mean())
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'selected')
    args = p.parse_args()
    torch.set_num_threads(1)
    with (args.root/'core.csv').open('w',buffering=1) as f:
        jobs = [(c,s) for c,s,k in tasks() if k==4]
        for i,(c,s) in enumerate(jobs,1):
            row = analyze(args.root,c,s)
            if i==1:
                writer = csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(f'{i}/{len(jobs)} {c} {s}',flush=True)
