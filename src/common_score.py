"""Held-out paired evaluation, with post-training restriction and no-switch controls."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from calibrate import Q
from common_base import DEFAULT,FRESH,JOBS,base,data,raw_path
from common_okhs import Reference,load_bank,pairs_for,contains
from common_trial import NEW,CONTROLS,archived
from dynamics import CASES,trajectories
from limited_okhs import Limited,load_model
from operators import forecast
from run import ROOT
from selected_core import common_pair
from selected_okhs import load_selected
from selected_score import errors,diagnostics
from selected_trial import parallel

SPLITS = dict(new=81000000,repeat=84000000)
LABELS = ('common','masked','unrestricted','single','free','post','same_post',
          'fixed','oracle','limited','full','calibrated','original','reference')


def cohort(case,seed):
    if seed in FRESH:
        return 'fresh'
    return 'archive' if archived(case,seed) else 'expanded'


def models(case,seed,root):
    folder = root/case/str(seed)
    original = base(case,seed,root)
    full = base(case,seed,root)
    banks = {}
    for name in NEW:
        banks[name],meta = load_bank(folder/name/'weights.pt')
        if name=='common':
            core = meta['core']
    if archived(case,seed):
        prev = ROOT/'results'
        full_path = prev/'joint'/case/str(seed)/'joint'/'weights.pt'
        limited = load_model(case,seed,prev/'limited'/case/str(seed)/'joint4'/'weights.pt')
        banks['free'],_ = load_selected(prev/'selected'/case/str(seed)/'4'/'utility'/'weights.pt')
    else:
        full_path = folder/'full'/'weights.pt'
        with np.load(folder/'limited'/'initial.npz') as spec:
            limited = Limited(base(case,seed,root),dict(spec),False)
        limited.load_state_dict(torch.load(folder/'limited'/'weights.pt',map_location='cpu',
                                           weights_only=True))
        banks['free'],_ = load_bank(folder/'free'/'weights.pt')
    full.load_state_dict(torch.load(full_path,map_location='cpu',weights_only=True))
    return dict(full=full,limited=limited,calibrated=original),banks,core


def compatible_choices(loss,mask):
    ids = np.flatnonzero(mask)
    return ids[loss[ids].argmin(0)]


@torch.no_grad()
def controls(banks,core,v,n,tt,ref):
    known = torch.from_numpy(v[:,:n])
    pred,_,_,_ = banks['common'].run(known,tt,'utility',ref)
    fixed = int(errors(pred[:,:,n:].numpy(),v[:,n:]).mean(1).argmin())
    m = banks['free']
    _,idx,_,_ = m.run(known,tt,'utility',ref)
    post,allowed,_ = common_pair(pairs_for(m).numpy(),m.ids.numpy(),idx.numpy())
    same = contains(core[None],m.ids)[0].numpy()
    return fixed,post,allowed,same


@torch.no_grad()
def evaluate(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/case/str(seed)
    x,v,t = data(case,seed,root)
    _,cut,lo,hi = CASES[case]
    past = t<=cut+1e-12
    n = int(past.sum())
    tt = torch.from_numpy(t)
    proxy = Reference(x,n)
    old,banks,core = models(case,seed,root)
    fixed,post,allowed,same = controls(banks,core,v,n,tt,proxy(v[:,0]))
    with np.load(raw_path(case,seed,root)/'forecasts.npz') as f:
        w,c = f['W'].T,f['readout']
    def classic(obs):
        z = old['calibrated'].net.encoder(torch.from_numpy(obs[:,0])).numpy()
        return forecast(w,c,z,obs,t,past,Q)[:,n:]
    group = cohort(case,seed)
    if group=='archive':
        prev = ROOT/'results'/'selected'/case/str(seed)/'4'
        with np.load(prev/'new.npz') as f:
            check = trajectories(case,f['x0'],t,Q,4)
            known = torch.from_numpy(check[:,:n].copy())
            for key,m in old.items():
                e = errors(m.predict(known,tt).numpy()[:,n:],check[:,n:])
                np.testing.assert_allclose(e,f[key],rtol=1e-6,atol=1e-14)
            np.testing.assert_allclose(errors(classic(known.numpy()),check[:,n:]),f['original'],
                                       rtol=1e-6,atol=1e-14)
            pred,idx,_,_ = banks['free'].run(known,tt,'utility',proxy(known[:,0]))
            np.testing.assert_array_equal(idx.numpy(),f['ids_utility'])
            np.testing.assert_allclose(errors(pred[idx,torch.arange(len(idx)),n:].numpy(),check[:,n:]),
                                       f['utility'],rtol=1e-6,atol=1e-14)
            with (prev.parents[2]/'core.csv').open() as log:
                saved = next(r for r in csv.DictReader(log) if r['case']==case and int(r['seed'])==seed)
            np.testing.assert_array_equal(post,np.fromstring(saved['pair'],sep=' ',dtype=int))
            choices = compatible_choices(errors(pred[:,:,n:].numpy(),proxy(known[:,0]).numpy()),allowed)
            e = errors(pred[choices,torch.arange(len(idx)),n:].numpy(),check[:,n:])
            np.testing.assert_allclose(e.mean()/f['utility'].mean(),float(saved['new_ratio']),rtol=1e-6)
    rows = []
    d = banks['common'].matrices()[1].numpy()
    sub = np.ix_(core.numpy(),core.numpy())
    spectrum = np.linalg.eigvals(d[sub])
    for split,offset in SPLITS.items():
        rng = np.random.default_rng(offset+list(CASES).index(case))
        truth = trajectories(case,rng.uniform(lo,hi,(512,len(lo))),t,Q,4)
        obs = truth[:,:n].copy()
        target = truth[:,n:]
        known = torch.from_numpy(obs)
        ref = proxy(obs[:,0])
        out = dict(x0=obs[:,0],reference=errors(ref.numpy(),target),original=errors(classic(obs),target))
        examples = dict(time=t,n=n,truth=truth[:6])
        inspect,choices = {},{}
        for key,m in old.items():
            y = m.predict(known,tt).numpy()[:,n:]
            out[key] = errors(y,target)
            examples[key] = y[:6]
            inspect[key] = (m,m.matrix,None)
        for name,m in banks.items():
            paths,idx,mat,q = m.run(known,tt,'utility',ref)
            y = paths[:,:,n:].numpy()
            loss = errors(y,target)
            inspect[name] = m.base,mat,q
            def save(label,ids):
                out[label] = loss[ids,np.arange(len(known))]
                out['ids_'+label] = ids
                choices[label] = (name,ids)
                examples[label] = y[ids[:6],np.arange(6)]
            save(name,idx.numpy())
            if name=='common':
                save('fixed',np.full(len(obs),fixed))
                save('oracle',loss.argmin(0))
                out.update(candidates=m.ids.numpy(),core=core.numpy(),eigenvalues=spectrum,
                           post_pair=post,per_candidate=loss)
            if name=='free':
                ranks = errors(y,ref.numpy())
                save('post',compatible_choices(ranks,allowed))
                save('same_post',compatible_choices(ranks,same))
            del paths,y,loss
        diag = diagnostics(inspect,truth,t,cut,old['calibrated']) if split=='new' else {}
        for name in LABELS:
            e = out[name]
            if not np.isfinite(e).all():
                raise ArithmeticError((case,seed,name))
            row = dict(case=case,seed=seed,group=group,split=split,method=name,
                       mse=e.mean(),rank=len(old['full'].matrix),defect='',distinct='',nsets='',
                       core=' '.join(map(str,core.tolist())),post_pair=' '.join(map(str,post)))
            if name in choices:
                key,ids = choices[name]
                row.update(distinct=len(np.unique(ids)),nsets=len(banks[key].ids))
                if name in ('single','fixed'):
                    row['nsets'] = 1
                elif name in ('post','same_post'):
                    row['nsets'] = int((allowed if name=='post' else same).sum())
                if diag:
                    row['defect'] = diag[key][1][ids].mean()
                    out['defect_'+key] = diag[key][1]
            elif name in diag:
                row['defect'] = diag[name][0]
            rows.append(row)
        np.savez_compressed(folder/(split+'.npz'),**out)
        if split=='new':
            np.savez_compressed(folder/'examples.npz',**examples)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    jobs = [(c,s,args.root) for c,s in JOBS]
    for c,s,root in jobs:
        for name in NEW+(() if archived(c,s) else CONTROLS):
            if not (root/c/str(s)/name/'fit.json').exists():
                p.error(f'Incomplete training: {c}/{s}/{name}')
    results = parallel(evaluate,jobs,args.workers)
    with (args.root/'scores.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=results[0][0])
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)
