"""Score M4 Hourly and rolling ETTh forecasts. No fitting or model selection on targets."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from bench_score import write,smape
from extra_fit import (DEFAULT,SEEDS,STEP,DeepOKHS,M4_IDS,ETT,HORIZONS,TRAIN,VALID,END,
                       LOOKBACK,ett_data,hourly)

MODEL = 'Deep OKHS'


def mase_scale(x):
    d = np.mean(np.abs(x[24:]-x[:-24]))
    if not np.isfinite(d) or d<=0:
        raise ValueError('MASE denominator')
    return d


def m4_errors(y,p,scale):
    if p.shape!=y.shape or p.shape!=(len(scale),48) or not np.isfinite(p).all():
        raise ValueError('Expected one finite 48-hour forecast per series')
    return np.array([[smape(t,a),np.mean(abs(t-a))/s] for t,a,s in zip(y,p,scale)])


def m4(root,refs_only=False):
    train = hourly(root/'input'/'Hourly-train.csv')
    target = hourly(root/'input'/'Hourly-test.csv')
    y = np.stack([target[c] for c in M4_IDS])
    scale = np.array([mase_scale(train[c]) for c in M4_IDS])
    with np.load(root/'input'/'hourly_refs.npz') as f:
        pred = dict(f)
    np.testing.assert_allclose(pred['Naive'],np.array([[train[c][-1]]*48 for c in M4_IDS]))
    np.testing.assert_allclose(pred['sNaive'],np.array([np.tile(train[c][-24:],2) for c in M4_IDS]))
    if not refs_only:
        p = []
        for c in M4_IDS:
            np.testing.assert_array_equal(train[c],np.load(root/'past'/(c+'.npy')))
            with np.load(root/'runs'/c/str(SEEDS[0])/'output.npz') as d:
                p.append(d['prediction'])
        pred[MODEL] = np.stack(p)
        write(root/'m4_submission.csv',[dict(id=c,**{f'F{i+1}':v for i,v in enumerate(row)})
                                         for c,row in zip(M4_IDS,p)])
    errors = {m:m4_errors(y,a,scale) for m,a in pred.items()}
    norm = errors['Naive2'].mean(0)
    detail,results = [],[]
    for m,e in errors.items():
        avg = e.mean(0)
        wins = int(sum(errors[MODEL][:,0]<e[:,0])) if MODEL in errors else None
        ties = int(sum(errors[MODEL][:,0]==e[:,0])) if MODEL in errors else None
        results.append(dict(model=m,smape=avg[0],mase=avg[1],owa=np.mean(avg/norm),
                            deep_wins_smape=wins,ties=ties))
        for i,c in enumerate(M4_IDS):
            detail.append(dict(case=c,model=m,length=len(train[c]),scale=scale[i],smape=e[i,0],mase=e[i,1]))
    results.sort(key=lambda r:r['owa'])
    if not refs_only:
        write(root/'m4.csv',results)
        write(root/'m4_detail.csv',detail)
    for r in results:
        print(r['model'],*[round(r[k],5) for k in ('smape','mase','owa')],r['deep_wins_smape'],flush=True)
    return results


def ett_windows(z,starts):
    if min(starts)<LOOKBACK or max(starts)>len(z):
        raise ValueError('Invalid forecast origins')
    return z[starts[:,None]+np.arange(-LOOKBACK,0)]


def per_window(y,p):
    if p.shape!=y.shape or not np.isfinite(p).all():
        raise ValueError('Bad prediction')
    d = np.abs(p-y)
    return np.column_stack([(d*d).mean((1,2)),d.mean((1,2))])


def ett_case(root,name):
    raw = ett_data(root/'input'/(name+'.csv'))
    mu,sd = raw[:TRAIN].mean(0),raw[:TRAIN].std(0)
    z = (raw-mu)/sd
    models = {}
    for seed in SEEDS:
        run = root/'runs'/name/str(seed)
        with np.load(run/'output.npz') as d:
            np.testing.assert_allclose(d['mu'],mu)
            np.testing.assert_allclose(d['sd'],sd)
            models[str(seed)] = DeepOKHS.load(run/'fit'/'model.pt'),d['basis']
    known = z[:TRAIN]
    dmd = np.linalg.lstsq(known[:-1],known[1:],rcond=1e-9)[0]
    mats = np.array([np.linalg.matrix_power(dmd,i) for i in range(1,max(HORIZONS)+1)])
    errors,examples = {},{}
    time = np.arange(LOOKBACK+max(HORIZONS))*STEP
    for offset in range(VALID,END-min(HORIZONS)+1,96):
        starts = np.arange(offset,min(offset+96,END-min(HORIZONS)+1))
        x = ett_windows(z,starts)
        # Forecast first. The history for origin t ends at t-1 even inside the test set.
        preds = {s:m.predict(x@b,time=time)@b.T for s,(m,b) in models.items()}
        preds['last'] = np.broadcast_to(x[:,[-1]],(len(x),max(HORIZONS),7))
        preds['daily'] = np.tile(x[:,-24:],(1,max(HORIZONS)//24,1))
        preds['DMD'] = np.einsum('bi,tij->btj',x[:,-1],mats)
        if offset==VALID:
            examples.update({k:v[0] for k,v in preds.items()})
            examples['truth'] = z[VALID:VALID+max(HORIZONS)]
            examples['history'] = x[0]
        for h in HORIZONS:
            keep = starts+h<=END
            if not keep.any():
                continue
            y = z[starts[keep,None]+np.arange(h)]
            for label,p in preds.items():
                errors.setdefault((label,h),[]).append(per_window(y,p[keep,:h]))
    summary,details,arrays = [],[],{}
    for (label,h),parts in errors.items():
        err = np.concatenate(parts)
        if err.shape!=(END-VALID-h+1,2):
            raise ValueError('Missing rolling windows')
        arrays[f'{label}_{h}'] = err
        stats = dict(dataset=name,horizon=h,n=len(err),model=label,mse=err[:,0].mean(),mae=err[:,1].mean())
        if label.isdigit():
            details.append(stats)
        else:
            summary.append(dict(**stats,source='local'))
    for h in HORIZONS:
        mean = np.mean([arrays[f'{s}_{h}'].mean(0) for s in SEEDS],axis=0)
        summary.append(dict(dataset=name,horizon=h,n=END-VALID-h+1,model=MODEL,mse=mean[0],mae=mean[1],source='local'))
        print(name,h,mean,flush=True)
    np.savez_compressed(root/(name+'_errors.npz'),**arrays)
    np.savez_compressed(root/(name+'_example.npz'),**examples)
    return summary,details


def ett(root):
    torch.set_num_threads(1)
    rows,seeds = [],[]
    for name in ETT:
        r,s = ett_case(root,name)
        rows.extend(r)
        seeds.extend(s)
    with (root/'input'/'ett_paper.csv').open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(**r,n='',source='iTransformer Table 10'))
    write(root/'ett.csv',rows)
    write(root/'ett_seeds.csv',seeds)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--task',choices=['m4','ett','refs','all'],default='all')
    a = p.parse_args()
    if a.task in ('ett','all'):
        ett(a.root)
    if a.task in ('m4','refs','all'):
        m4(a.root,a.task=='refs')
