"""Paired polynomial dictionary ablations using the original calibration and joint loss."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from calibrate import ROOT, CASES, Q, prepare, search, mse, source
from dynamics import trajectories
from joint_okhs import JointModel, predict_joint
from joint_trial import JOBS, fit_joint, inputs
from limited_okhs import Limited, initialize, predict_limited
from refine_modes import evolution, fit_amplitude, initial, apply, predict_prefix
from run import Model, json_file

FIXED = ('six0','six1','six2','six5')
AUTO = ('net','affine','hybrid','poly')
REDUCED = ('net2','hybrid2')
SPLITS = {'new':43100000,'repeat':46100000}


@torch.no_grad()
def dictionaries(d):
    pool = [(d['initial_score'],d['original'])]
    polynomial = []
    for degree in range(6):
        search(d,degree,collect=pool)
        if degree:
            search(dict(d),degree,polynomial_only=True,collect=polynomial)
    def pick(candidates):
        return min(candidates,key=lambda pair:pair[0])[1]
    choices = {'net':pick(r for r in pool if r[1]['degree']==0),
               'affine':pick(r for r in pool if r[1]['degree']<=1),
               'hybrid':pick(pool),'poly':pick(polynomial)}
    # Older generator matrices may be views of a transpose. L-BFGS needs contiguous gradients.
    for spec in choices.values():
        if spec['label']=='original':
            spec['matrix'] = np.ascontiguousarray(spec['matrix'])
            spec['readout'] = np.ascontiguousarray(spec['readout'])
    for label in FIXED:
        degree = int(label[-1])
        fixed = pool
        if not any(s['degree']==degree and len(s['matrix'])==6 and s['label']!='original'
                   for _,s in pool):
            fixed = []
            search(dict(d),degree,collect=fixed,svd_rtol=1e-10)
        choices[label] = pick((loss,spec) for loss,spec in fixed if spec['degree']==degree
                              and len(spec['matrix'])==6 and spec['label']!='original')
    return choices


@torch.no_grad()
def refine(d,spec):
    """Same alternating B,C estimates and validation stopping as refine_modes.run."""
    x,valid,t,p,net = (d[k] for k in ('x','val','t','p','model'))
    steps = evolution(spec['matrix'],t,d.get('q',Q))
    z = initial(spec,net,x)
    c = spec['readout']
    b = np.eye(len(c))
    best = dict(readout=c,initial_map=b,anchor=1e-6)
    score = mse(apply(steps,spec,net,valid,p,(c,b,1e-6)),valid,p)
    trace = [(0,1e-6,score)]
    stalls = 0
    for i in range(1,501):
        teacher = fit_amplitude(steps,c,x,z@b,1e-6)
        b = np.linalg.lstsq(z,teacher,rcond=1e-7)[0]
        propagated = np.einsum('bi,tij->btj',z@b,steps)
        c = np.linalg.lstsq(propagated.reshape(-1,len(c)),x.reshape(-1,x.shape[-1]),rcond=1e-7)[0]
        prior = score
        for anchor in (1e-8,1e-6,1e-4,.01,1.):
            loss = mse(apply(steps,spec,net,valid,p,(c,b,anchor)),valid,p)
            trace.append((i,anchor,loss))
            if loss<score:
                best = dict(readout=c,initial_map=b,anchor=anchor)
                score = loss
        stalls = stalls+1 if prior==0 or 1-score/prior<.01 else 0
        if stalls>=5:
            return best,trace
    raise ArithmeticError('Calibration has not plateaued')


def train(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/case/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'models.json').is_file():
        return len(set(json.loads((folder/'models.json').read_text()).values()))
    d = prepare(case,seed)
    chosen = dictionaries(d)
    original = ROOT/'results'/'calibration'/case/f'seed-{seed}'/'calibration.npz'
    with np.load(original) as f:
        assert str(f['label']) == chosen['hybrid']['label']
        np.testing.assert_allclose(f['matrix'],chosen['hybrid']['matrix'],rtol=1e-9,atol=1e-11)
    done = {}
    manifest = {}
    for name,spec in chosen.items():
        key = ('pure' if name=='poly' else 'mixed',spec['label'])
        if key not in done:
            done[key] = name
            out = folder/name
            out.mkdir(exist_ok=True)
            if not (out/'fit.json').exists():
                params,trace = refine(d,spec)
                np.savez(out/'spec.npz',**spec)
                np.savez(out/'params.npz',**params)
                np.savetxt(out/'calibration.csv',trace,delimiter=',',header='iteration,anchor,mse',comments='')
                model = JointModel(d['model'],spec,params)
                fit_joint(model,d['x'],d['val'],d['t'],case,seed,'joint',out)
        manifest[name] = done[key]
    for name in REDUCED:
        parent = name[:-1]
        if parent=='hybrid' and manifest['hybrid']==manifest['net']:
            manifest[name] = 'net2'
            continue
        manifest[name] = name
        out = folder/name
        out.mkdir(exist_ok=True)
        if (out/'fit.json').exists():
            continue
        spec = chosen[parent]
        with np.load(folder/manifest[parent]/'params.npz') as f:
            base = JointModel(d['model'],spec,dict(f))
        params,_ = initialize(base,d['x'],d['val'],d['t'],int(d['p'].sum()),2)
        np.savez(out/'params.npz',**params)
        model = Limited(base,params,False)
        fit_joint(model,d['x'],d['val'],d['t'],case,seed,'joint',out)
    json_file(folder/'models.json',manifest)
    return len(set(manifest.values()))


def load(case,seed,root,name,trained=True):
    folder = root/case/str(seed)
    targets = json.loads((folder/'models.json').read_text())
    path = folder/targets[name]
    parent = folder/targets[name[:-1] if name in REDUCED else name]
    net = Model(len(CASES[case][2]),6,24).double()
    net.load_state_dict(torch.load(source(case,seed)/'best.pt',map_location='cpu',weights_only=True))
    with np.load(parent/'spec.npz') as data, np.load(parent/'params.npz') as params:
        spec = dict(data)
        spec['degree'] = int(spec['degree'])
        model = JointModel(net,spec,dict(params))
    if name in REDUCED:
        with np.load(path/'params.npz') as f:
            model = Limited(model,dict(f),False)
    if trained:
        model.load_state_dict(torch.load(path/'weights.pt',weights_only=True,map_location='cpu'))
    return model.eval()


@torch.no_grad()
def score(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/case/str(seed)
    _,_,t = inputs(case,seed)
    _,cut,lo,hi = CASES[case]
    prefix = t<=cut+1e-12
    prev = ROOT/'results'
    rows = []
    for split,offset in SPLITS.items():
        rng = np.random.default_rng(offset+list(CASES).index(case))
        starts = rng.uniform(lo,hi,(512,len(lo)))
        truth = trajectories(case,starts,t,Q,4)
        obs = truth[:,prefix].copy()
        saved = dict(x0=starts)
        for method in AUTO+FIXED+REDUCED:
            for trained in (False,True):
                model = load(case,seed,root,method,trained)
                pred = model.predict(torch.from_numpy(obs),torch.from_numpy(t)).numpy()
                if method=='hybrid':
                    ref = (predict_joint(case,seed,obs,t,prev/'joint'/case/str(seed)/'joint'/'weights.pt')
                           if trained else predict_prefix(case,seed,obs,t))
                    np.testing.assert_allclose(pred,ref,rtol=1e-7,atol=1e-9)
                if method=='hybrid2' and trained:
                    ref = predict_limited(case,seed,obs,t,prev/'limited'/case/str(seed)/'joint2'/'weights.pt')
                    np.testing.assert_allclose(pred,ref,rtol=1e-7,atol=1e-9)
                errors = np.mean((pred[:,~prefix]-truth[:,~prefix])**2,axis=(1,2))
                assert np.isfinite(errors).all()
                stage = 'joint' if trained else 'start'
                saved[method+'_'+stage] = errors
                rows.append(dict(case=case,seed=seed,split=split,method=method,stage=stage,
                                 degree=model.spec['degree'],rank=len(model.matrix),
                                 dictionary_rank=model.basis.shape[1],mse=errors.mean()))
        np.savez_compressed(folder/(split+'.npz'),**saved)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['train','score'])
    p.add_argument('--root',type=Path,default=ROOT/'results'/'polynomials')
    p.add_argument('--workers',type=int,default=5)
    args = p.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    worker = train if args.action=='train' else score
    if worker == score:
        for c,s in JOBS:
            if not (args.root/c/str(s)/'models.json').is_file():
                p.error(f'Unfinished training: {c}/{s}')
    begin = monotonic()
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(worker,(c,s,args.root)):(c,s) for c,s in JOBS}
        for i,task in enumerate(as_completed(tasks),1):
            results[tasks[task]] = task.result()
            elapsed = monotonic()-begin
            print(f'{i}/{len(tasks)} {tasks[task]} elapsed {elapsed:.1f}s ETA {elapsed*(len(tasks)/i-1):.1f}s',flush=True)
    if worker == score:
        with (args.root/'scores.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=results[JOBS[0]][0])
            writer.writeheader()
            for job in JOBS:
                writer.writerows(results[job])
    else:
        print('Distinct optimizations:',sum(results.values()),flush=True)
