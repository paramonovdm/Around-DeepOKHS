"""Train the full joint Deep OKHS method on observed data only, with rolling windows."""
import argparse
import contextlib
import gzip
import json
import lzma
from pathlib import Path
import struct
import traceback
import numpy as np
import torch

from deep_okhs import DeepOKHS
from run import ROOT
from selected_trial import parallel

DEFAULT = ROOT/'results'/'benchmarks'
SEEDS = (41,53,67)
LASER = ('SantaFe1','SantaFe6')
KNOWN, BLOCK, STEP = 20,30,.05
DATA = 'test_multivariate__pts_per_period_100__periods_12.json.gz'


def laser(path,n):
    # The pinned TSPred RDX2 files contain one XDR big-endian integer column.
    raw = lzma.decompress(path.read_bytes())
    marker = struct.pack('>III',1,13,n)
    if not raw.startswith(b'RDX2\nX\n') or raw.count(marker)!=1:
        raise ValueError('Expected the original Santa Fe A integer column')
    return np.frombuffer(raw,dtype='>i4',count=n,offset=raw.index(marker)+12).astype(float)[:,None]


def prepare(root):
    folder = root/'past'
    folder.mkdir(exist_ok=True)
    with gzip.open(root/'input'/DATA) as fp:
        data = json.load(fp)
    assert len(data)==133
    shapes = {}
    for case,series in data.items():
        v = np.asarray(series['values'][:1000],dtype=float)
        assert len(series['values'])==1200 and len(v)==1000 and np.isfinite(v).all()
        np.save(folder/(case+'.npy'),v)
        shapes[case] = v.shape[1]
    np.save(folder/'SantaFe.npy',laser(root/'input'/'SantaFe.A.rda',1000))
    (root/'dimensions.json').write_text(json.dumps(shapes,indent=2))
    return shapes


def windows(x,count):
    length = KNOWN+BLOCK
    starts = np.linspace(0,len(x)-length,count).round().astype(int)
    return x[starts[:,None]+np.arange(length)]


def transform(x,case):
    if x.ndim!=2 or len(x)!=1000 or not np.isfinite(x).all():
        raise ValueError('Expected only the known 1000 samples')
    mu = x[:800].mean(0)
    scale = x[:800].std(0).clip(1e-12)
    z = (x-mu)/scale
    basis = np.eye(z.shape[1])
    if z.shape[1]>6:
        _,sv,vt = np.linalg.svd(z[:800],full_matrices=False)
        # Do not fit a generator to a numerically null PCA direction (MacArthur).
        rank = min(6,int(np.sum(sv>sv[0]*1e-8)))
        basis = vt[:rank].T
    def embed(y):
        if case=='SantaFe6':
            return np.lib.stride_tricks.sliding_window_view(y[:,0],6)[:,::-1].copy()
        return y@basis
    train,valid = embed(z[:800]),embed(z[800:])
    return windows(train,32),windows(valid,12),valid[-KNOWN:][None],mu,scale,basis


def invert(y,case,mu,scale,basis):
    return (y[...,:1] if case=='SantaFe6' else y@basis.T)*scale+mu


def observed(root,case):
    return np.load(root/'past'/('SantaFe.npy' if case in LASER else case+'.npy'))


def forecast(m,x,horizon,recursive=False):
    if not recursive:
        return m.predict(x,time=np.arange(KNOWN+horizon)*STEP)
    out = []
    while sum(len(v[0]) for v in out)<horizon:
        try:
            y = m.predict(x)
        except ArithmeticError:
            # Preserve valid blocks and mark the unavailable tail explicitly.
            y = np.full((len(x),horizon-sum(v.shape[1] for v in out),x.shape[-1]),np.nan)
            out.append(y)
            break
        out.append(y)
        x = y[:,-KNOWN:].copy()
    return np.concatenate(out,axis=1)[:,:horizon]


def fit(job):
    case,seed,root = job
    torch.set_num_threads(1)
    out = root/'runs'/case/str(seed)
    if (out/'predictions.npz').exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    a,b,obs,mu,scale,basis = transform(observed(root,case),case)
    with (out/'run.log').open('a',buffering=1) as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        try:
            if not (out/'fit'/'model.pt').exists():
                if (out/'fit').is_dir():
                    # Preserve diagnostics from incomplete attempts when resuming.
                    i = 1
                    while (out/f'incomplete-{i}').exists():
                        i += 1
                    (out/'fit').rename(out/f'incomplete-{i}')
                DeepOKHS.fit(a,b,np.arange(KNOWN+BLOCK)*STEP,KNOWN,out/'fit',
                             q=1.,seed=seed,save_stages=True)
            h = 100 if case in LASER else 200
            results = dict(mu=mu,scale=scale,basis=basis)
            for key,src in [('joint','model'),('original','original'),('calibrated','calibrated')]:
                m = DeepOKHS.load(out/'fit'/(src+'.pt'))
                val = m.predict(b[:,:KNOWN])
                diff = invert(val,case,mu,scale,basis)-invert(b[:,KNOWN:],case,mu,scale,basis)
                results['val_'+key] = np.mean(diff**2)
                results[key] = invert(forecast(m,obs,h)[0],case,mu,scale,basis)
                if key=='joint':
                    try:
                        results['recursive'] = invert(forecast(m,obs,h,True)[0],case,mu,scale,basis)
                    except (ValueError,ArithmeticError,RuntimeError):
                        traceback.print_exc()
                        results['recursive'] = np.full_like(results[key],np.nan)
            np.savez_compressed(out/'predictions.npz',**results)
        except Exception:
            traceback.print_exc()
            raise


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=5)
    a = p.parse_args()
    dims = prepare(a.root)
    cases = [*LASER,'Lorenz','Rossler']+[c for c in dims if c not in ('Lorenz','Rossler')]
    jobs = [(c,s,a.root) for s in SEEDS for c in cases]
    parallel(fit,jobs,a.workers)
