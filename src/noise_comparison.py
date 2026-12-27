"""Paired input perturbations. Run from the project root, see the local PLAN.md."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist
from noise_fit import JOBS, DEFAULT, training, run_dir, DeepOKHS, inputs
from noise_trial import Predictor, metrics, archive, paired, noise_arrays, write
from calibrate import ROOT, source, Q, CASES
from operators import fixed_models, forecast
from run import Model
from primary_score import baseline, features, solve
from primary_fit import DEFAULT as DATA, STEP, sample

OUT = ROOT/'results/noise-comparison'
LEVELS = (0.,.1,1.,5.,10.,20.)
METHODS = ['joint','original','OKHS','Kernel DMD','DMD','EDMD','DMD-history',
           'EDMD-history','ridge','RBF']


def direct(train, valid, m, rbf):
    """Multioutput ridge with a free intercept or Gaussian kernel ridge."""
    mu = train.mean((0,1))
    sd = train.std((0,1))
    if not 0 < m < train.shape[1] or np.any(sd<=0):
        raise ValueError('Invalid prefix length or scale')
    def flat(z):
        return ((z-mu)/sd).reshape(len(z),-1)
    a, y = flat(train[:,:m]), flat(train[:,m:])
    b, target = flat(valid[:,:m]), flat(valid[:,m:])
    x0, y0 = a.mean(0), y.mean(0)
    width = np.median(pdist(a))
    best = np.inf
    for f in ([.25,.5,1.,2.,4.] if rbf else [0.]):
        if f:
            def kernel(z, w=width*f):
                return np.exp(-cdist(z,a,'sqeuclidean')/(2*w*w))
        else:
            def kernel(z):
                return (z-x0)@(a-x0).T
        k = kernel(a)
        col = k.mean(0)
        def center(k0, c=col):
            return k0-k0.mean(1,keepdims=True)-c+c.mean()
        vals,u = np.linalg.eigh(center(k))
        kval = center(kernel(b))
        for ridge in (1e-10,1e-8,1e-6,1e-4,1e-2,1.):
            alpha = ridge*max(vals[-1],1.)
            coef = u@((u.T@(y-y0))/(np.maximum(vals,0)+alpha)[:,None])
            loss = np.mean((kval@coef+y0-target)**2)
            if loss < best:
                best = loss
                saved = (kernel,center,coef,ridge,f)
    kernel,center,coef,ridge,f = saved
    def predict(z):
        if z.shape[1:] != train[:,:m].shape[1:]:
            raise ValueError('Expected only the known prefix')
        return (center(kernel(flat(z)))@coef+y0).reshape(len(z),-1,len(sd))*sd+mu
    return predict,dict(ridge=ridge,width_factor=f,validation_nmse=best)


def modal(mat, readout, feat, t, m, discrete):
    mask = np.arange(len(t)) < m
    def predict(x):
        if x.shape[1]!=m:
            raise ValueError('Expected only the known prefix')
        return forecast(mat,readout,feat(x[:,0]),x,t,mask,Q,discrete)[:,m:]
    return predict


def transition(train,method):
    z=features(train,method)
    return solve(z[:,:-1].reshape(-1,z.shape[-1]), z[:,1:].reshape(-1,z.shape[-1]))


def transition_methods(train,t,m,method):
    w=transition(train,method)
    d=train.shape[-1]
    h=len(t)-m
    feat=lambda x:features(x,method)
    def last(z):
        if z.shape[1:]!=(m,d):
            raise ValueError('Expected only the known prefix')
        a=feat(z[:,-1])
        out=[]
        for _ in range(h):
            a=a@w
            out.append(a[:,:d])
        return np.stack(out,axis=1)
    return last,modal(w,np.eye(len(w),d),feat,t,m,True)


@torch.no_grad()
def original_models(case, seed, train, valid, t, m):
    path=source(case,seed)
    spec=json.loads((path/'okhs_rank.json').read_text())
    mask=np.arange(len(t))<m
    res={}
    for scale in set(spec['chosen_scale'].values()):
        ok,kd,diag=fixed_models(train,valid,t,mask,Q,12,'cpu',scale)
        for name,model,discrete in [('OKHS',ok,False),('Kernel DMD',kd,True)]:
            if spec['chosen_scale'][name]!=scale:
                continue
            if name=='OKHS':
                assert diag['selected_rank']==spec[str(float(scale))]['selected_rank']
            mat,read,feat=model
            res[name]=modal(mat,read,lambda z,f=feat:f(torch.as_tensor(z)).numpy(),t,m,discrete)
    net=Model(train.shape[-1],6,24).double().eval()
    net.load_state_dict(torch.load(path/'best.pt',weights_only=True,map_location='cpu'))
    with np.load(path/'forecasts.npz') as f:
        res['original']=modal(f['W'].T,f['readout'],lambda z:net.encoder(torch.as_tensor(z)).numpy(),t,m,False)
        # The stored test is distinct from the fresh comparison sample.
        check=np.load(path/'data.npz')['test'][:,:m]
        for i,name in enumerate(['Kernel DMD','OKHS','original']):
            np.testing.assert_allclose(res[name](check),f['predictions'][i][:,m:],atol=1e-6,rtol=1e-5)
    return res


def predictors(case,seed,train_pct):
    if train_pct is None:
        a,b,t=inputs(case,seed)
        scale=a.std((0,1))
        model=archive(case,seed)
    else:
        a,b,t,scale=training(case,seed,train_pct)
        model=DeepOKHS.load(run_dir(DEFAULT,case,seed,'history',train_pct)/'model.pt')
    m=model.known
    assert m==sum(t<=CASES[case][1]+1e-12)
    pred={'joint':Predictor(model,t)}
    params={}
    for key in ('DMD','EDMD'):
        pred[key],pred[key+'-history']=transition_methods(a,t,m,key)
    for key in ('ridge','RBF'):
        pred[key],params[key]=direct(a,b,m,key=='RBF')
    if train_pct is None:
        pred.update(original_models(case,seed,a,b,t,m))
    return a,scale,m,pred,params


def summarize(p,base,target,scale):
    if not (np.isfinite(p).all() and np.isfinite(base).all()):
        return {k:np.inf for k in ('rmse','shift','p95_shift','over10','native_mse')},None
    scores,shift,err=metrics(p,base,target,scale)
    return {k:scores[k] for k in ('rmse','shift','p95_shift','over10','native_mse')},np.stack([shift,err])


@torch.no_grad()
def fractional(case,seed,train_pct,folder):
    a,scale,m,models,params=predictors(case,seed,train_pct)
    with np.load(ROOT/'results/joint'/case/str(seed)/'fresh.npz') as f:
        y=f['truth']
    x,target=y[:,:m],y[:,m:]
    base={k:f(x) for k,f in models.items()}
    rows,by_start=[],{}
    for kind,z in noise_arrays(x,scale,a,case,seed):
        if kind=='all':
            levels=LEVELS if train_pct is None else (0.,1.,5.)
        elif kind in ('ar90','bias','spike') and train_pct is None:
            levels=(1.,5.)
        else:
            continue
        for pct in levels:
            obs=(x+z*scale*(pct/100)).reshape(-1,m,len(scale)) if pct else x
            for key,f in models.items():
                p=f(obs).reshape(-1,*target.shape) if pct else base[key][None]
                val,by=summarize(p,base[key],target,scale)
                rows.append(dict(case=case,seed=seed,train='archive' if train_pct is None else train_pct,
                                 kind=kind,pct=pct,method=key,**val))
                if by is not None:
                    by_start[f'{key}_{kind}_{pct:g}']=by
    np.savez_compressed(folder.with_suffix('.npz'),**by_start)
    folder.with_suffix('.json').write_text(json.dumps(params,indent=2))
    return rows


@torch.no_grad()
def ordinary(case,seed):
    dojo='_' in case
    folder=DATA/'runs'/f'{case}-{seed}'
    model=DeepOKHS.load(folder/'fit/model.pt')
    with np.load(folder/'norm.npz') as f:
        mu,sd=f['mu'],f['std']
    name=case.split('_')[0]+f'_{seed}' if dojo else case
    train=sample(DATA,case,seed)
    rows=[]
    for slot,split in enumerate(('id','ood') if dojo else ('test',)):
        y=np.load(DATA/'input'/f'{name}.npz')[split]
        t=np.arange(y.shape[1])*STEP
        x=y[:,0]
        index=sum((i+1)*ord(c) for i,c in enumerate(case))
        noise=paired(np.random.default_rng([9203,index,slot,seed]),x.shape)
        base={}
        for pct in (0.,1.,5.):
            obs=(x+sd*noise*(pct/100)).reshape(-1,x.shape[1]) if pct else x
            for key in ('joint','DMD','EDMD','SINDy'):
                if key=='joint':
                    p=mu+sd*model.predict(((obs-mu)/sd)[:,None],time=t)
                else:
                    p=baseline(train,obs,len(t)-1,key)
                p=p.reshape(-1,*y[:,1:].shape)
                if not pct:
                    base[key]=p[0]
                    saved=np.load(folder/'forecast.npz')[split+'_'+('Deep' if key=='joint' else key)]
                    np.testing.assert_allclose(p[0],saved,rtol=2e-6,atol=1e-7,equal_nan=True)
                for h in ((39,) if dojo else (50,200)):
                    val,_=summarize(p[:,:,:h],base[key][:,:h],y[:,1:h+1],sd)
                    rows.append(dict(case=case,seed=seed,split=split,h=h,pct=pct,method=key,**val))
    return rows


def run(out,group):
    out.mkdir(exist_ok=True,parents=True)
    folder=out/'runs'
    folder.mkdir(exist_ok=True)
    jobs=list(JOBS)
    if group=='external':
        jobs=[(case,s) for case in ('spring','pendulum','double','lds_256','lorenz_256','lv_256') for s in [41,53,67]]
    if group=='training':
        jobs=[(c,s,p) for c,s in JOBS for p in (0.,1.,5.)]
    started=monotonic()
    rows=[]
    for i,job in enumerate(jobs,1):
        path=folder/(group+'-'+'-'.join(f'{z:g}' if isinstance(z,float) else str(z) for z in job)+'.csv')
        if path.exists():
            with path.open() as f:
                block=list(csv.DictReader(f))
        else:
            block=ordinary(*job) if group=='external' else fractional(*job[:2],job[2] if len(job)==3 else None,path)
            tmp=path.with_suffix('.tmp')
            write(tmp,block)
            tmp.replace(path)
        rows.extend(block)
        dt=monotonic()-started
        print(f'{group} {i}/{len(jobs)} {job} elapsed {dt:.1f}s ETA {dt*(len(jobs)/i-1):.1f}s',flush=True)
    write(out/f'{group}.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',nargs='+',choices=['primary','training','external'])
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    torch.set_num_threads(1)
    for group in args.group:
        run(args.out,group)
