"""Fit 2+2 Deep OKHS and paired controls, using only training and validation data."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch

from common_base import OLD,FRESH,JOBS,DEFAULT,base,data
from common_okhs import Common,Reference
from dynamics import CASES
from joint_okhs import TrainingBatch,calibrated_model
from joint_trial import fit_joint
from limited_okhs import Limited,initialize
from selected_trial import parallel
from run import json_file,ROOT

NEW = ('common','masked','single','unrestricted')
CONTROLS = ('free','limited','full')


def archived(case,seed):
    return seed in OLD and len(calibrated_model(case,seed).matrix)>4


def fit(job):
    case,seed,method,root = job
    torch.set_num_threads(1)
    out = root/case/str(seed)/method
    out.mkdir(parents=True,exist_ok=True)
    if (out/'fit.json').is_file():
        return
    x,v,t = data(case,seed,root)
    start = base(case,seed,root)
    cut = CASES[case][1]
    n = int((t<=cut+1e-12).sum())
    if method in ('limited','full'):
        if method=='limited':
            params,_ = initialize(start,x,v,t,n,4)
            np.savez(out/'initial.npz',**params)
            start = Limited(start,params,False)
        try:
            fit_joint(start,x,v,t,case,seed,'joint',out)
        except ArithmeticError as exc:
            # A non-finite line search must not replace an earlier finite checkpoint.
            if str(exc)!='Nonfinite training objective' or not (out/'weights.pt').exists():
                raise
            with (out/'history.csv').open() as f:
                valid = [r for r in csv.DictReader(f) if np.isfinite(float(r['validation_mse']))]
            if not valid:
                raise
            row = min(valid,key=lambda r:float(r['validation_mse']))
            json_file(out/'fit.json',dict(case=case,seed=seed,variant='joint',
                      iteration=int(row['iteration']),validation=float(row['validation_mse']),
                      stopped=str(exc)))
        return
    batch = TrainingBatch(x,t,cut,start)
    model = Common(start)
    reference = Reference(x,n)
    val = torch.from_numpy(v)
    ref,vref = reference.crossfit(),reference(v[:,0])
    meta = model.prepare(batch,val,vref,method)
    active = method not in ('masked','free')
    with torch.no_grad():
        scale = model.objective_terms(batch,ref,active).clamp_min(1e-18)
        scale[2] = max(scale[2],batch.target.square().mean()*1e-4)
        weights = scale.new_tensor([1.,.05,.05])/scale
    opt = torch.optim.LBFGS([p for p in model.parameters() if p.requires_grad],
                            max_iter=5,history_size=30,line_search_fn='strong_wolfe',
                            tolerance_change=1e-12)
    def closure():
        opt.zero_grad()
        loss = model.objective_terms(batch,ref,active)@weights
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite objective')
        loss.backward()
        return loss

    begin = monotonic()
    best,stale = np.inf,0
    with (out/'history.csv').open('w',buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(['iteration','train_mse','integral','reconstruction','validation_mse',
                         'distinct_choices','seconds'])
        for step in range(0,81,5):
            if step:
                opt.step(closure)
            with torch.no_grad():
                y,idx,_,_ = model.run(val[:,:n],batch.times,'utility',vref)
                loss = (y[:,:,n:]-val[:,n:]).square().mean((2,3))
                score = loss[idx,torch.arange(len(idx))].mean().item()
                values = model.objective_terms(batch,ref,active).tolist()
            writer.writerow([step,*values,score,len(idx.unique()),monotonic()-begin])
            if score<best:
                best,chosen,stale = score,step,0
                torch.save(dict(case=case,seed=seed,method=method,n=n,times=batch.times,
                                weights=model.state_dict(),history=batch.x,**meta),out/'weights.pt')
            else:
                stale += 1
            if stale>=5:
                break
    json_file(out/'fit.json',dict(case=case,seed=seed,method=method,rank=len(start.matrix),
                                  candidates=len(model.ids),iteration=chosen,validation=best,
                                  mandatory=meta['core'].tolist() if method not in ('free','unrestricted') else [],
                                  seconds=monotonic()-begin))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    jobs = [(c,s,m,args.root) for c,s in JOBS for m in NEW+(CONTROLS if not archived(c,s) else ())]
    parallel(fit,jobs,args.workers)
