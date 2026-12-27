"""Paired comparison on new starts. No training or tuning on test outcomes."""
import argparse
import csv
import numpy as np
import torch
from pathlib import Path

from amplitude_modes import Four,checked_scores,pair_inputs,RULES,GLOBAL
from calibrate import Q
from common_base import JOBS,OLD,DEFAULT as BANKS,base,data
from common_okhs import load_bank
from common_trial import archived
from dynamics import CASES,trajectories
from run import ROOT
from selected_okhs import Reference,Selected,load_selected
from selected_trial import parallel
from utility_predict import load

DEFAULT = ROOT/'results'/'amplitude'
SPLITS = {'new':91000000,'repeat':94000000}
METHODS = (*RULES,'spectral','fixed','proxy','random','oracle')


def choose(score,proxy,fixed,spectral):
    return {**{k:v.argmax(0) for k,v in score.items()},'proxy':proxy,
            'fixed':np.full(len(proxy),fixed),'spectral':np.full(len(proxy),spectral)}


def save(folder,label,case,seed,split,x0,sets,loss,ids):
    if not np.isfinite(loss).all():
        raise ArithmeticError('Nonfinite errors')
    ids['oracle'] = loss.argmin(0)
    path = folder/label/case/str(seed)
    path.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path/(split+'.npz'),x0=x0,candidates=sets,mse=loss,**ids)
    rows = []
    best = loss.min(0)
    for key in METHODS+(() if label=='pair' else GLOBAL):
        error = loss.mean(0) if key=='random' else loss[ids[key],np.arange(len(x0))]
        rows.append(dict(bank=label,case=case,seed=seed,split=split,method=key,n=len(x0),
                         candidates=len(sets),mse=error.mean(),near=int((error<=1.1*best).sum()),
                         distinct='' if key=='random' else len(np.unique(ids[key])),
                         changed=int((ids['amplitude']!=ids['rescaled']).sum())))
    return rows


def four_bank(case,seed,kind,x,v,t,n):
    core = []
    if kind=='neutral':
        m = Selected(base(case,seed,BANKS),4)
        m.initialize(torch.from_numpy(x),torch.from_numpy(v),torch.from_numpy(t),n)
    elif kind=='free' and archived(case,seed):
        m,_ = load_selected(ROOT/'results'/'selected'/case/str(seed)/'4'/'utility'/'weights.pt')
    else:
        m,state = load_bank(BANKS/case/str(seed)/kind/'weights.pt')
        if kind=='common':
            core = state['core'].numpy()
    return Four(m,torch.from_numpy(t),n,x,core)


@torch.no_grad()
def trial(job):
    case,seed,folder = job
    torch.set_num_threads(1)
    x,v,t = data(case,seed,BANKS)
    end,cut,lo,hi = CASES[case]
    n = int((t<=cut+1e-12).sum())
    ref = Reference(x,n)
    tests = {}
    for key,offset in SPLITS.items():
        rng = np.random.default_rng(offset+list(CASES).index(case))
        x0 = rng.uniform(lo,hi,(512,len(lo)))
        tests[key] = (x0,trajectories(case,x0,t,Q,4),ref(x0).numpy())
    rows = []
    for kind in ('common','free','neutral'):
        bank = four_bank(case,seed,kind,x,v,t,n)
        predictions,_ = bank.run(v[:,:n])
        fixed = int(((predictions-v[None,:,n:])**2).mean((1,2,3)).argmin())
        # Confirm that our QR-to-modal conversion leaves the original forecasts intact.
        direct = bank.bank.run(torch.from_numpy(v[:,:n]),torch.from_numpy(t),'utility',ref(v[:,0]))[0]
        np.testing.assert_allclose(predictions,direct[:,:,n:].numpy(),rtol=1e-8,atol=1e-11)
        for split,(x0,truth,guide) in tests.items():
            ids,loss = [],[]
            for ix in np.array_split(np.arange(len(x0)),8):
                y,score = bank.run(truth[ix,:n].copy())
                score.update(bank.from_encoder(x0[ix]))
                proxy = ((y-guide[ix])**2).mean((2,3)).argmin(0)
                ids.append(choose(score,proxy,fixed,bank.spectral))
                loss.append(((y-truth[ix,n:])**2).mean((2,3)))
            choices = {k:np.concatenate([batch[k] for batch in ids]) for k in ids[0]}
            rows.extend(save(folder,kind,case,seed,split,x0,bank.ids,np.hstack(loss),choices))
    if seed in OLD:
        u,tfar = load(ROOT/'results'/'utility'/'new'/case/f'{seed}_model.npz')
        far = t>=(end+cut)/2-1e-10
        np.testing.assert_allclose(t[far],tfar)
        m = u.model
        pairs = np.array([p if len(p)==2 else (p[0],-1) for p in m.pairs])
        spectral = np.argmax([m.eig[list(p)].real.mean() for p in m.pairs])
        for split,(x0,truth,_) in tests.items():
            score = checked_scores(*pair_inputs(u,x0))
            old = u.controls(x0)['energy_score'](0.)
            np.testing.assert_allclose(score['energy'].T/len(lo),old,rtol=1e-7,atol=1e-12)
            ids = choose(score,u.scores(x0).argmax(1),m.common,spectral)
            pred = m.candidates(x0)[0]
            loss = ((pred-truth[:,None,far])**2).mean((2,3)).T
            rows.extend(save(folder,'pair',case,seed,split,x0,pairs,loss,ids))
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    results = parallel(trial,[(c,s,args.root) for c,s in JOBS],args.workers)
    with (args.root/'scores.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=results[0][0])
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)
