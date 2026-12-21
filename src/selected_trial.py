"""Train each hard selector separately. No test trajectories are read here."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from joint_trial import JOBS, inputs
from joint_okhs import calibrated_model, TrainingBatch
from dynamics import CASES
from run import ROOT, json_file
from selected_okhs import Selected, Reference

RULES = ('utility','maps','spectral','random','loo')


def tasks():
    return [(case,seed,k) for case,seed in JOBS for k in (2,4)
            if k<len(calibrated_model(case,seed).matrix)]


def train(job):
    case,seed,k,rule,root = job
    out = root/case/str(seed)/str(k)/rule
    if (out/'fit.json').exists():
        return
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    x,v,t = inputs(case,seed)
    m = Selected(calibrated_model(case,seed),k)
    batch = TrainingBatch(x,t,CASES[case][1],m.base)
    n = batch.n
    val = torch.from_numpy(v)
    initial = m.initialize(batch.x,val,batch.times,n)
    if rule=='maps':
        for name,p in m.named_parameters():
            p.requires_grad_(name in ('b','c'))
    proxy = Reference(x,n)
    train_ref,val_ref = proxy.crossfit(),proxy(v[:,0])
    with torch.no_grad():
        scale = m.losses(batch,rule,train_ref).clamp_min(1e-18)
        scale[2] = max(scale[2],1e-4*batch.target.square().mean())
        weight = scale.new_tensor([1.,.05,.05])/scale
    opt = torch.optim.LBFGS([p for p in m.parameters() if p.requires_grad],
                            max_iter=5,history_size=30,line_search_fn='strong_wolfe',
                            tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = m.losses(batch,rule,train_ref)@weight
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite objective')
        loss.backward()
        return loss

    best,stale,start = np.inf,0,monotonic()
    with (out/'history.csv').open('w',buffering=1) as log:
        w = csv.writer(log)
        w.writerow(['iteration','train_mse','integral','reconstruction','validation_mse',
                    'distinct_choices','seconds'])
        for it in range(0,81,5):
            if it:
                opt.step(closure)
            with torch.no_grad():
                y,idx,_,_ = m.run(val[:,:n],batch.times,rule,val_ref)
                pred = y[:,:,n:] if idx is None else y[idx,torch.arange(len(idx)),n:]
                score = (pred-val[:,n:]).square().mean().item()
                values = m.losses(batch,rule,train_ref).tolist()
            w.writerow([it,*values,score,len(y) if idx is None else len(idx.unique()),monotonic()-start])
            if score<best:
                best,chosen,stale = score,it,0
                torch.save(dict(case=case,seed=seed,rule=rule,rank=k,weights=m.state_dict(),
                                n=n,times=batch.times,history=batch.x),out/'weights.pt')
            else:
                stale += 1
            if stale>=5:
                break
    json_file(out/'fit.json',dict(case=case,seed=seed,rank=k,rule=rule,iteration=chosen,
                                  validation=best,candidates=len(initial),seconds=monotonic()-start))


def parallel(worker,jobs,workers):
    start = monotonic()
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(worker,j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            job = futures[f]
            if f.exception():
                print('FAILED',job,repr(f.exception()),flush=True)
                continue
            results[job] = f.result()
            elapsed = monotonic()-start
            print(f'{i}/{len(jobs)} {job[:-1]} elapsed {elapsed:.1f}s '
                  f'ETA {elapsed*(len(jobs)/i-1):.1f}s',flush=True)
    if len(results)!=len(jobs):
        raise ArithmeticError('Incomplete jobs, see log')
    return [results[j] for j in jobs]


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'selected')
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    jobs = [(*job,rule,args.root) for job in tasks() for rule in RULES]
    parallel(train,jobs,args.workers)
