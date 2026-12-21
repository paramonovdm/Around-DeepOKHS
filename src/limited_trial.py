"""Train rank-constrained forecasts and rescore the previous methods on identical starts."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from calibrate import ROOT, CASES, Q
from dynamics import trajectories
from individual_modes import IndividualForecast
from joint_okhs import TrainingBatch, calibrated_model, predict_joint
from joint_trial import JOBS, inputs
from limited_okhs import Limited, initialize, predict_limited
from refine_modes import predict_prefix
from run import json_file

METHODS = ('maps2','dynamics2','space2','joint2','direct2','joint4')


def save(path, model, case, seed):
    torch.save(dict(case=case,seed=seed,weights=model.state_dict(),
                    anchor=model.anchor,direct=model.direct),path)


def train(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/case/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    x,val,t = inputs(case,seed)
    cut = CASES[case][1]
    n = int(np.sum(t<=cut+1e-12))
    base = calibrated_model(case,seed)
    starts = {}
    for method in METHODS:
        rank = int(method[-1])
        direct = method == 'direct2'
        out = folder/method
        if len(base.matrix)<=rank or (out/'fit.json').exists():
            continue
        out.mkdir(exist_ok=True)
        if (rank,direct) not in starts:
            params, initial = initialize(base,x,val,t,n,rank,direct)
            starts[rank,direct] = params,initial
            start = Limited(base,params,direct)
            label = 'start_x0' if direct else f'start{rank}'
            save(folder/(label+'.pt'),start,case,seed)
        params,initial = starts[rank,direct]
        model = Limited(base,params,direct)
        model.matrix.requires_grad_(method!='maps2')
        model.projector.requires_grad_(method not in ('maps2','dynamics2'))
        model.shifts.requires_grad_(method in ('joint2','direct2','joint4'))
        model.decoder.requires_grad_(model.projector.requires_grad)
        batch = TrainingBatch(x,t,cut,model)
        v = torch.from_numpy(val)
        objective = 'initial' if direct else 'joint'
        with torch.no_grad():
            scale = batch.losses(model,objective).clamp_min(1e-18)
            scale[2] = max(scale[2],1e-4*batch.target.square().mean())
            weights = torch.tensor([1.,.05,.05],dtype=torch.float64)/scale
        opt = torch.optim.LBFGS([p for p in model.parameters() if p.requires_grad],
                                max_iter=5,history_size=30,line_search_fn='strong_wolfe',
                                tolerance_change=1e-12)
        def closure():
            opt.zero_grad()
            loss = batch.losses(model,objective) @ weights
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite training objective')
            loss.backward()
            return loss

        best,stale,begin = np.inf,0,monotonic()
        with (out/'history.csv').open('w',buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(['iteration','train_mse','integral','reconstruction','validation_mse','seconds'])
            for step in range(0,81,5):
                if step:
                    opt.step(closure)
                with torch.no_grad():
                    pred = model.predict(v[:,:1 if direct else n],batch.times)
                    score = (pred[:,n:]-v[:,n:]).square().mean().item()
                    losses = batch.losses(model,objective).tolist()
                if not step:
                    np.testing.assert_allclose(score,initial,rtol=1e-6,atol=1e-15)
                writer.writerow([step,*losses,score,monotonic()-begin])
                if score < best:
                    best,chosen,stale = score,step,0
                    save(out/'weights.pt',model,case,seed)
                else:
                    stale += 1
                    if stale>=5:
                        break
        json_file(out/'fit.json',dict(case=case,seed=seed,variant=method,rank=rank,
                                      full_rank=len(base.matrix),iteration=chosen,validation=best,
                                      start=initial,ids=params['ids'].tolist(),anchor=params['anchor']))
        print(case,seed,method,chosen,'validation',f'{best:.5g}',flush=True)


def evaluate(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/case/str(seed)
    old = ROOT/'results'/'joint'/case/str(seed)
    x,v,t = inputs(case,seed)
    _,cut,lo,hi = CASES[case]
    past = t<=cut+1e-12
    full = calibrated_model(case,seed)
    def encode(init):
        with torch.no_grad():
            return full.encode(torch.from_numpy(init)).numpy()
    indiv = IndividualForecast.from_history(full.matrix.detach().numpy(),Q,t[~past],encode,
                                           x[:,0],x[:,~past])
    indiv.tune(x[:,0],x[:,~past],v[:,0],v[:,~past])
    rng = np.random.default_rng(31200000+list(CASES).index(case))
    unseen = trajectories(case,rng.uniform(lo,hi,(512,len(lo))),t,Q,4)
    rows = []
    with np.load(old/'fresh.npz') as f:
        prev = f['truth']
        np.testing.assert_array_equal(f['prefix'],past)
        np.testing.assert_array_equal(f['time'],t)
    for split,values in [('new',unseen),('previous',prev)]:
        obs = values[:,past].copy()
        pred = {'baseline':predict_prefix(case,seed,obs,t)[:,~past],
                'full':predict_joint(case,seed,obs,t,old/'joint'/'weights.pt')[:,~past]}
        if split=='previous':
            with np.load(old/'fresh.npz') as f:
                for key,key2 in [('baseline','baseline'),('full','joint')]:
                    np.testing.assert_allclose(pred[key],f[key2][:,~past],rtol=1e-8,atol=1e-10)
        _,pred['individual'] = indiv.forecast(obs[:,0])
        for method in (*METHODS,'start2','start4','start_x0'):
            if method.endswith('4') and len(full.matrix)<=4:
                continue
            path = folder/method/'weights.pt' if method in METHODS else folder/(method+'.pt')
            known = obs[:,:1] if method in ('direct2','start_x0') else obs
            pred[method] = predict_limited(case,seed,known,t,path)[:,~past]
        target = values[:,~past]
        errors = {m:np.mean((y-target)**2,axis=(1,2)) for m,y in pred.items()}
        for m,e in errors.items():
            assert np.isfinite(e).all()
            rows.append(dict(case=case,seed=seed,split=split,method=m,mse=e.mean(),
                             full_rank=len(full.matrix),individual_rule=indiv.rule))
        np.savez_compressed(folder/(split+'.npz'),x0=obs[:,0],**errors)
        if split=='new':
            np.savez_compressed(folder/'examples.npz',time=t,past=past,truth=values[:5],
                                **{k:y[:5] for k,y in pred.items()})
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['train','score'])
    p.add_argument('--root',type=Path,default=ROOT/'results'/'limited')
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    jobs = [(c,s,args.root) for c,s in JOBS]
    if args.action=='score':
        for c,s,root in jobs:
            rank = len(calibrated_model(c,s).matrix)
            for method in METHODS:
                if int(method[-1])<rank and not (root/c/str(s)/method/'fit.json').exists():
                    p.error(f'Missing {c}/{s}/{method}')
    start,records = monotonic(),[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,rows in enumerate(pool.map(train if args.action=='train' else evaluate,jobs),1):
            if rows:
                records.extend(rows)
            elapsed = monotonic()-start
            print(f'{i}/{len(jobs)} {elapsed:.1f}s ETA {elapsed*(len(jobs)/i-1):.1f}s',flush=True)
    if records:
        with (args.root/'scores.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
