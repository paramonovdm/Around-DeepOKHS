"""Zimmering et al., low-pass filter: saved reconstruction and two extrapolation splits."""
import argparse
import contextlib
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from bench_score import write
from deep_okhs import DeepOKHS
from papers_dk import DEFAULT
from selected_trial import parallel

SEEDS = (0,8,42,98)
TASKS = ('Reconstruction','Extrapolation','Independent')
PARTS = ('train','val','test')


def l1(n,seed,scale=1.):
    # Caputo L1 with the explicit right-hand side as used by the authors' integrator.
    # The first saved value is after one update. The repository relabels it t=0.
    state = np.random.RandomState(seed).uniform(-scale,scale,25)
    y = [state]
    w = np.diff(np.arange(n+1,dtype=float)**.2)
    for k in range(n):
        memory = w[k:0:-1]@np.diff(np.asarray(y),axis=0)
        y.append(y[-1]-.5*.1**.8*math.gamma(1.2)*y[-1]-memory)
    return np.array(y[1:]).T[:,:,None].copy()


def data(root,task,part):
    i = PARTS.index(part)
    if task=='Reconstruction':
        folder = root/'input'/'filter'/part
        raw = np.stack([np.loadtxt(folder/f'sample_{j}.csv.gz',delimiter=',',skiprows=1) for j in range(25)])
        np.testing.assert_allclose(raw[:,:,0],np.broadcast_to(.1*np.arange(200),(25,200)),atol=3e-6)
        return raw[:,:,1:].copy()
    if task not in TASKS:
        raise ValueError(task)
    # mod_task_parameters changes the seed only in the Reconstruction branch.
    return l1((15,30,100)[i],42+i if task=='Independent' else 42)


def variant(q):
    return 'nf' if q==.8 else 'ordinary' if q==1 else 'matched'


def author_order(root,task,seed):
    experiment = 'Reconstruction' if task=='Reconstruction' else 'Extrapolation'
    path = root/'input'/'nfde_weights'/experiment/str(seed)/'config.json'
    return float(json.loads(path.read_text())['model']['alpha'])


def run(job):
    task,seed,q,root = job
    torch.set_num_threads(1)
    dest = root/variant(q)/task/str(seed)
    if q is None:
        q = author_order(root,task,seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'output.npz').exists():
        return
    x,v = [data(root,task,part) for part in PARTS[:2]]
    t = .1*np.arange(x.shape[1])
    with (dest/'training.log').open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        if not (dest/'fit'/'model.pt').exists():
            if (dest/'fit').exists():
                (dest/'fit').rename(dest/f'incomplete-{len(list(dest.glob("incomplete-*")))}')
            DeepOKHS.fit(x,v[:,:len(t)],t,1,dest/'fit',q=q,seed=seed)
        model = DeepOKHS.load(dest/'fit'/'model.pt')
        y = data(root,task,'test')
        def predict(a):
            return np.concatenate((a[:,:1],model.predict(a[:,:1],time=.1*np.arange(a.shape[1]))),axis=1)
        np.savez_compressed(dest/'output.npz',prediction=predict(y),truth=y,validation=predict(v),
                            validation_truth=v,train=x,time=.1*np.arange(y.shape[1]))


def reference(root,task,model,mode):
    folder = root/'input'/'logs'/('FDELowPassFilter'+task+'_'+mode+'_time')
    def at100(path):
        with path.open() as f:
            row = list(csv.DictReader(f))[99]
            assert int(row[''])==99
            return row
    scores = np.array([float(at100(folder/f'{model}_{s}.csv')['test']) for s in SEEDS])
    row = at100(folder/f'{model}_test_mean_std.csv')
    np.testing.assert_allclose([scores.mean(),scores.std(ddof=1)],[float(row[k]) for k in ('mean','std')],rtol=1e-8)
    return scores


def summarize(root,q=.8):
    prefix = "filter" if q==.8 else variant(q)
    rows,details = [],[]
    for task in TASKS:
        losses = []
        for seed in SEEDS:
            with np.load(root/variant(q)/task/str(seed)/'output.npz') as d:
                e = (d['prediction']-d['truth'])**2
                losses.append(e.mean())
                details.append(dict(task=task,seed=seed,mse=e.mean(),future=e[:,1:].mean(),
                                    unseen=e[:,15:].mean() if task!='Reconstruction' else '',
                                    val=np.mean((d['validation']-d['validation_truth'])**2)))
        rows.append(dict(task=task,model='Deep OKHS',time_input=False,mean=np.mean(losses),std=np.std(losses,ddof=1)))
        if task=='Independent' or q!=.8:
            continue
        for model in ['FDE','NODE']:
            for mode in ('without','with'):
                r = reference(root,task,model,mode)
                rows.append(dict(task=task,model='NFDE' if model=='FDE' else model,time_input=mode=='with',
                                 mean=r.mean(),std=r.std(ddof=1)))
    write(root/(prefix+'.csv'),rows)
    write(root/(prefix+'_seeds.csv'),details)
    write(root/'l1_check.csv',[dict(split=p,max_abs_difference=np.max(abs(data(root,'Reconstruction',p)-l1(200,42+i,1+.5*i))))
                               for i,p in enumerate(PARTS)])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=2)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--ordinary',action='store_true')
    group.add_argument('--matched',action='store_true')
    args = p.parse_args()
    q = None if args.matched else 1. if args.ordinary else .8
    parallel(run,[(t,s,q,args.root) for t in TASKS for s in SEEDS],args.workers)
    summarize(args.root,q)
