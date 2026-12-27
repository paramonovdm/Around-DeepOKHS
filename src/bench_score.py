"""Score held-out forecasts. Archived models are checked against the original targets."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from bench_fit import DATA, DEFAULT, LASER, SEEDS, laser, observed

STAGES = ('joint','original','calibrated','recursive')
HORIZONS = (1,5,10,20,30,50,100,150,200)
LOCAL = ('mean','last','DMD','EDMD','VAR')
FILES = {'ESN':'esn','NVAR':'nvar','Neural ODE':'neural_ode'}


def write(path,rows):
    with path.open('w',newline='') as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(y,p):
    if y.shape!=p.shape or not y.size or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError('Mismatched or invalid forecast')


def smape(y,p):
    check(y,p)
    d = np.abs(y)+np.abs(p)
    return 200*np.mean(np.divide(np.abs(y-p),d,out=np.zeros_like(y,dtype=float),where=d>0))


def nmse(y,p):
    check(y,p)
    den = np.sum((y-y.mean())**2)
    if not den:
        raise ValueError('Constant test series')
    return np.sum((y-p)**2)/den


def rollout(x,k,h):
    result = []
    for _ in range(h):
        x = x@k
        result.append(x)
    return np.asarray(result)


def var(x,h,lag,ridge):
    mu,sd = x.mean(0),x.std(0).clip(1e-12)
    z = (x-mu)/sd
    a = np.lib.stride_tricks.sliding_window_view(z,lag,axis=0).transpose(0,2,1)
    a = a.reshape(len(a),-1)
    u = a[:-1]
    k = np.linalg.solve(u.T@u+ridge*len(u)*np.eye(u.shape[1]),u.T@z[lag:])
    history = a[-1].copy()
    out = []
    for _ in range(h):
        y = history@k
        out.append(y)
        history = np.concatenate([history[z.shape[1]:],y])
    return np.array(out)*sd+mu


def controls(x,h):
    # Validation uses only the end of the observed series. Refit VAR on all known data.
    out = {'mean':np.tile(x.mean(0),(h,1)), 'last':np.tile(x[-1],(h,1))}
    out['DMD'] = rollout(x[-1],np.linalg.lstsq(x[:-1],x[1:],rcond=1e-9)[0],h)
    mu,sd = x.mean(0),x.std(0).clip(1e-12)
    z = (x-mu)/sd
    i,j = np.triu_indices(z.shape[1])
    lift = np.column_stack([np.ones(len(z)),z,z[:,i]*z[:,j]])
    a = lift[:-1]
    k = np.linalg.solve(a.T@a+1e-6*len(a)*np.eye(a.shape[1]),a.T@lift[1:])
    out['EDMD'] = rollout(lift[-1],k,h)[:,1:1+z.shape[1]]*sd+mu
    best,lag,ridge = min((np.mean((var(x[:-h],h,l,r)-x[-h:])**2),l,r)
                         for l in (1,5,10,20,40) for r in (1e-6,1e-3,.1))
    out['VAR'] = var(x,h,lag,ridge)
    return out,dict(lag=lag,ridge=ridge,val_mse=best)


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def references(folder,truth):
    refs = {c:{} for c in truth}
    audit = []
    def add(c,m,p,s,v):
        y = truth[c]
        p = np.asarray(p,dtype=float)
        v = np.asarray(v,dtype=float)
        if len(v) not in (len(y)-1,len(y)) or v.shape!=y[:len(v)].shape or not np.allclose(v,y[:len(v)],atol=1e-10,rtol=1e-9):
            raise ValueError((c,m,'reference target mismatch'))
        actual = smape(y,p)
        if not np.isclose(actual,s,rtol=1e-7,atol=1e-9):
            raise ValueError((c,m,actual,s))
        refs[c][m] = p
        audit.append(dict(case=c,model=m,stored_target_length=len(v),forecast_length=len(p),
                          published=s,recomputed=actual,abs_diff=abs(s-actual)))
    for c,row in read(folder/('results_'+DATA)).items():
        for m,r in row.items():
            if m!='values':
                add(c,m,r['prediction'],r['smape'],row['values'])
    for m,name in FILES.items():
        for c,r in read(folder/f'results_{name}_multivariate.json.gz').items():
            add(c,m,r['traj_pred'],r['smape'],r['traj_true'])
    return refs,audit


def trained(root,case):
    out = {}
    for seed in SEEDS:
        with np.load(root/'runs'/case/str(seed)/'predictions.npz') as f:
            out[seed] = {k:f[k] for k in f.files}
    return out


def choose_laser(runs):
    scores = {case:np.mean([r['val_joint'] for r in runs[case].values()]) for case in LASER}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError('Invalid validation')
    return min(scores,key=scores.get),scores


def laser_scores(root):
    runs = {case:trained(root,case) for case in LASER}
    choice,valid = choose_laser(runs)
    past = observed(root,choice)
    ctrl,params = controls(past,100)
    y = laser(root/'input'/'SantaFe.A.cont.rda',100)
    store = dict(truth=y,**ctrl)
    rows = []
    for case,r in runs.items():
        for key in STAGES:
            scores = {}
            for seed,d in r.items():
                p = d[key]
                store[f'{case}_{key}_{seed}'] = p
                scores[f'seed_{seed}'] = nmse(y,p) if np.isfinite(p).all() else np.inf
            rows.append(dict(input=case,selected=choice==case,model=key,validation_joint=valid[case],
                             nmse=np.median(list(scores.values())),**scores))
    rows.extend(dict(input='scalar',selected='',model=k,validation_joint='',nmse=nmse(y,p)) for k,p in ctrl.items())
    write(root/'laser.csv',rows)
    np.savez_compressed(root/'controls'/'SantaFe.npz',**store)
    return dict(case='SantaFe',**params)


def summarize(root,dims,values):
    records = []
    models = sorted(set.union(*(set(v) for v in values.values())))
    common = {c for c,v in values.items() if all(m in v for m in models)}
    for group,cases in [('all',list(dims)),('no_pca',[c for c,d in dims.items() if d<=6]),
                        ('common',sorted(common))]:
        for m in models:
            pair = [c for c in cases if m in values[c]]
            if not pair:
                continue
            scores = np.array([values[c][m] for c in pair])
            ours = np.array([values[c]['joint'] for c in pair])
            for i,h in enumerate(HORIZONS):
                a,b = scores[:,i],ours[:,i]
                records.append(dict(group=group,model=m,horizon=h,n=len(a),median=np.median(a),
                                    mean=np.mean(a),joint_median=np.median(b),joint_mean=np.mean(b),
                                    joint_wins=int(sum(b<a)),ties=int(sum(b==a)),joint_losses=int(sum(b>a)),
                                    median_paired_difference=np.median(b-a)))
    write(root/'summary.csv',records)


def main(root):
    (root/'controls').mkdir(exist_ok=True)
    params = [laser_scores(root)]
    data = read(root/'input'/DATA)
    truth = {c:np.array(t['values'][1000:]) for c,t in data.items()}
    refs,audit = references(root/'input',truth)
    write(root/'reference_check.csv',audit)
    dims = {c:y.shape[1] for c,y in truth.items()}
    details,by_seed,all_scores = [],[],{}
    for idx,(case,y) in enumerate(truth.items(),1):
        x = observed(root,case)
        np.testing.assert_array_equal(x,data[case]['values'][:1000])
        ctrl,par = controls(x,len(y))
        params.append(dict(case=case,**par))
        np.savez_compressed(root/'controls'/(case+'.npz'),truth=y,**ctrl)
        runs = trained(root,case)
        def curve(p):
            return np.array([smape(y[:h],p[:h]) for h in HORIZONS])
        scores = {m:curve(p) for m,p in {**ctrl,**refs[case]}.items()}
        for key in STAGES:
            curves = []
            for seed,r in runs.items():
                p = r[key]
                ok = np.isfinite(p).all()
                if not ok and key!='recursive':
                    raise ArithmeticError((case,key,seed))
                # Only the supplementary block rollout can fail. Charge the maximum sMAPE.
                s = curve(p) if ok else np.array([
                    smape(y[:h],p[:h]) if np.isfinite(p[:h]).all() else 200. for h in HORIZONS])
                curves.append(s)
                by_seed.append(dict(case=case,seed=seed,model=key,finite=ok,smape=s[-1],
                                    max_abs=float(np.max(np.abs(p))),validation_mse=float(r.get('val_'+key,np.nan))))
            scores[key] = np.median(curves,axis=0)
        for key,s in scores.items():
            source = 'archive' if key in refs[case] else 'local' if key in ctrl else 'Deep OKHS'
            details.append(dict(case=case,dimension=dims[case],model=key,source=source,
                                **{f'h{h}':v for h,v in zip(HORIZONS,s)}))
        all_scores[case] = scores
        if idx%20==0 or idx==len(data):
            print(f'{idx}/{len(data)} systems scored',flush=True)
    write(root/'dysts.csv',details)
    write(root/'seeds.csv',by_seed)
    write(root/'var.csv',params)
    summarize(root,dims,all_scores)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    main(p.parse_args().root)
