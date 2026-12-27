"""Autonomous forecasts, paired controls and metrics. No target in any predictor."""
import argparse
from pathlib import Path
import numpy as np
import torch
from bench_score import smape, write
from primary_data import energy
from primary_fit import DEFAULT, STEP, KNOWN, DeepOKHS, cases, mg_series, parallel, sample


def r2(y,p):
    if not np.isfinite(p).all():
        return -np.inf
    den = ((y-y.mean(axis=0))**2).sum(axis=0)
    err = ((p-y)**2).sum(axis=0)
    return 1-err[den>0].sum()/den.sum() if den.sum() else float(np.array_equal(y,p))


def features(x,method):
    parts = [x]
    if method!='DMD':
        parts.append(np.ones_like(x[...,:1]))
    if method in ('EDMD','SINDy'):
        i,j = np.triu_indices(x.shape[-1])
        parts.append(x[...,i]*x[...,j])
    return np.concatenate(parts,axis=-1)


def solve(a,b):
    return np.linalg.lstsq(a,b,rcond=1e-10)[0]


def sparse(x):
    # Time is measured in sampling intervals. Normalize columns before thresholding.
    a = features(x,'SINDy').reshape(x.size//x.shape[-1],-1)
    b = np.gradient(x,axis=1,edge_order=2).reshape(len(a),-1)
    scale = np.linalg.norm(a,axis=0).clip(1e-12)
    a = a/scale
    w = solve(a,b)
    for k,v in enumerate(b.T):
        for _ in range(12):
            keep = np.abs(w[:,k]) >= .01*np.linalg.norm(v)
            if not keep.any():
                w[:,k] = 0
                break
            w[~keep,k] = 0
            w[keep,k] = solve(a[:,keep],v)
    return w/scale[:,None]


@np.errstate(over='ignore',invalid='ignore')
def baseline(x,initial,h,method):
    d = x.shape[-1]
    z = initial.copy()
    out = []
    if method=='SINDy':
        w = sparse(x)
        def f(t):
            return features(t,method)@w/4
        for _ in range(h):
            for _ in range(4):
                a = f(z)
                b = f(z+a/2)
                c = f(z+b/2)
                z = z+(a+2*b+2*c+f(z+c))/6
            out.append(z)
    else:
        u = features(x,method)
        a,b = [v.reshape(-1,u.shape[-1]) for v in (u[:,:-1],u[:,1:])]
        w = solve(a,b)
        z = features(z,method)
        for _ in range(h):
            z = z@w
            out.append(z[:,:d])
    return np.stack(out,axis=1)


def deep(m,x,h,mu,std):
    try:
        return mu+std*m.predict(((x-mu)/std)[:,None],time=STEP*np.arange(h+1))
    except ArithmeticError:
        if h==1:
            return np.full((len(x),1,x.shape[1]),np.nan)
        part = deep(m,x,h//2,mu,std)
        return np.pad(part,((0,0),(0,h-h//2),(0,0)),constant_values=np.nan)


def feedback(m,history,h,mu,std,direct=False):
    z = (history-mu)/std
    x = np.lib.stride_tricks.sliding_window_view(z,6)[-KNOWN:,::-1].copy()[None]
    out = np.full(h,np.nan)
    try:
        if direct:
            out[:] = m.predict(x,time=STEP*np.arange(KNOWN+h))[0,:,0]
        else:
            for j in range(h):
                out[j] = m.predict(x,time=STEP*np.arange(KNOWN+1))[0,0,0]
                new = np.r_[out[j],x[0,-1,:-1]]
                x = np.concatenate((x[:,1:],new[None,None]),axis=1)
    except ArithmeticError:
        pass
    return out*std+mu


def mg_scores(folder,root,i,m,mu,std):
    z = mg_series(root,i)
    y = z[751:]
    preds = {k:feedback(m,z[:751],750,mu,std,k=='direct') for k in ('Deep','direct')}
    preds.update(mean=np.full(750,z[:751].mean()),last=np.full(750,z[750]))
    for method in ('ESN','LSTM'):
        preds[method] = np.load(folder/f'{method}.npy')
    np.savez_compressed(folder/'forecast.npz',**preds)
    return [dict(offset=int(37.5*i),seed=i,method=k,h=h,failed=int(not np.isfinite(p[:h]).all()),
                 smape=smape(y[:h],p[:h]) if np.isfinite(p[:h]).all() else 200.)
            for k,p in preds.items() for h in (10,75,750)]


def mse(y,p):
    with np.errstate(over='ignore',invalid='ignore'):
        e = np.mean((y-p)**2)
    return e if np.isfinite(e) else np.inf


def score(job):
    group,case,seed,root = job
    torch.set_num_threads(1)
    folder = root/'runs'/f'{case}-{seed}'
    m = DeepOKHS.load(folder/'fit'/'model.pt')
    with np.load(folder/'norm.npz') as data:
        mu,std = data['mu'],data['std']
    if group=='mg':
        return mg_scores(folder,root,seed,m,mu,std)
    x = sample(root,case,seed)
    if group=='dojo':
        name = f"{case.split('_')[0]}_{seed}"
        splits = ('id','ood','continuous') if case.startswith('lv_') else ('id','ood')
    else:
        name = case if group=='ham' else 'ode'+case[-2:]
        splits = ('test',)
    rows,save = [],{}
    for split in splits:
        y = (np.load(root/'input'/f'continuous_{seed}.npy') if split=='continuous'
             else np.load(root/'input'/f'{name}.npz')[split])
        start,h = y[:,0],y.shape[1]-1
        preds = {'Deep':deep(m,start,h,mu,std)}
        for method in ('DMD','linear','EDMD','SINDy'):
            preds[method] = baseline(x,start,h,method)
        preds['last'] = np.repeat(start[:,None],h,axis=1)
        for k,p in preds.items():
            save[split+'_'+k] = p
            for l in ({'ham':(10,50,200),'dojo':(10,39)}.get(group,(h,))):
                full = np.concatenate((y[:,:1],p[:,:l]),axis=1)
                e = mse(y[:,1:l+1],p[:,:l])
                row = dict(case=case,seed=seed,split=split,method=k,h=l,mse=e,
                           failed=int(not np.isfinite(e)),n=len(x))
                if group=='ham':
                    with np.errstate(all='ignore'):
                        drift = abs(energy(case,p[:,:l])-energy(case,y[:,:1])).mean()
                    row.update(drift=drift if np.isfinite(drift) else np.inf)
                elif group=='dojo':
                    seen = np.isclose(start[:,None],x[None,:,0],rtol=0,atol=1e-11).all(-1).any(1)
                    row.update(benchmark_mse=mse(y[:,:l+1],full),seen=int(seen.sum()),
                               unseen_mse=mse(y[~seen,:l+1],full[~seen]) if not seen.all() else '')
                else:
                    with np.errstate(all='ignore'):
                        r = r2(y[0],full[0])
                    row.update(r2=r,success=int(r>.9),dim=y.shape[-1])
                rows.append(row)
    np.savez_compressed(folder/'forecast.npz',**save)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('groups',nargs='+')
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    for group in args.groups:
        jobs = [(group,case,s,args.root) for case,s in cases(group)]
        result = parallel(score,jobs,args.workers)
        write(args.root/f'{group}.csv',[row for rows in result for row in rows])
