"""Validate post-training generator calibration, then evaluate on unseen trajectories."""
import argparse
import csv
import json
import os
from itertools import product
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from numpy.polynomial.chebyshev import chebvander
from run import Model, ROOT
from dynamics import CASES, trajectories
from operators import quadrature, forecast

Q = .8
SEEDS = [41,53,67]
# In each round only training features and validation trajectories can affect selection.
DEGREES = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]


def raw_features(x, model, spec):
    encoded = model.encoder(torch.as_tensor(x)).detach().numpy()
    if spec['degree'] == 0:
        return encoded
    scaled = (x-spec['center'])/spec['scale']
    degree = spec['degree']
    tables = [chebvander(scaled[...,i],degree) for i in range(x.shape[-1])]
    powers = [p for p in product(range(degree+1),repeat=len(tables)) if sum(p)<=degree]
    polys = np.stack([np.prod([table[...,k] for table,k in zip(tables,p)],axis=0)
                      for p in powers],axis=-1)
    return np.concatenate((polys,encoded),axis=-1)


def predict(spec, model, x, t, p, q=Q):
    initial = raw_features(x[:,0],model,spec) @ spec['basis']
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        pred = forecast(spec['matrix'],spec['readout'],initial,x[:,p],t,p,q)
    if not np.isfinite(pred).all():
        raise ArithmeticError('nonfinite forecast')
    return pred


def mse(pred, x, p):
    return float(np.mean((pred[:,~p]-x[:,~p])**2))


def source(case,seed):
    series = 'comparison' if case in ('linear','logistic','lotka') else 'comparison-extension'
    return ROOT/'results'/series/case/f'seed-{seed}'


def prepare(case,seed):
    path = source(case,seed)
    with np.load(path/'data.npz') as d:
        x,val,t = d['train'],d['validation'],d['time']
    p = t<=CASES[case][1]+1e-12
    model = Model(x.shape[-1],6,24).double().eval()
    model.load_state_dict(torch.load(path/'best.pt',weights_only=True))
    with np.load(path/'forecasts.npz') as f:
        old = dict(degree=0,basis=np.eye(6),matrix=f['W'].T,readout=f['readout'],label='original')
    original = mse(predict(old,model,val,t,p),val,p)
    ends = np.unique(np.linspace(1,len(t)-1,32).round().astype(int))
    nodes,w = quadrature(x,t,t[ends],Q,20,'cpu')
    return dict(model=model,x=x,val=val,t=t,p=p,nodes=nodes.numpy(),w=w.numpy(),ends=ends,
                original=old,best=old,initial_score=original,score=original)


def search(d,degree, *, polynomial_only=False, collect=None, svd_rtol=1e-7):
    """Optionally collect all candidates for paired dictionary comparisons."""
    if polynomial_only and degree == 0:
        raise ValueError('A polynomial dictionary requires positive degree')
    model,x = d['model'],d['x']
    lo,hi = x.min(axis=(0,1)),x.max(axis=(0,1))
    spec = dict(degree=degree,center=(hi+lo)/2,scale=np.maximum((hi-lo)/2,1e-10))
    z = raw_features(x,model,spec)
    nodes_z = raw_features(d['nodes'],model,spec)
    if polynomial_only:
        # Exclude the encoder before whitening and before fitting W.
        z, nodes_z = z[..., :-6], nodes_z[..., :-6]
    flat = z.reshape(-1,z.shape[-1])
    # Whiten by the training snapshot metric. Integral residuals in arbitrary
    # encoder coordinates would otherwise depend on feature scale.
    _,s,vh = np.linalg.svd(flat,full_matrices=False)
    keep = s>s[0]*svd_rtol
    basis = vh[keep].T*(np.sqrt(len(flat))/s[keep])
    basis = basis[:,:min(28,basis.shape[1])]
    h = np.einsum('beqa,eq->bea',nodes_z,d['w'],optimize=True)
    delta = z[:,d['ends']]-z[:,:1]
    h = h.reshape(-1,h.shape[-1])@basis
    y = delta.reshape(-1,delta.shape[-1])@basis
    flat = flat@basis
    if polynomial_only:
        # Keep the existing inference interface, with zero neural contribution.
        basis = np.pad(basis, ((0,6),(0,0)))
    records = []
    for rank in sorted({min(k,basis.shape[1]) for k in [3,6,10,16,22,28]}):
        u,sv,vt = np.linalg.svd(h[:,:rank],full_matrices=False)
        target = u.T@y[:,:rank]
        readout = np.linalg.lstsq(flat[:,:rank],x.reshape(-1,x.shape[-1]),rcond=1e-10)[0]
        for ridge in [1e-10,1e-6,1e-3]:
            mat = (vt.T*(sv/(sv**2+ridge*sv[0]**2)))@target
            candidate = dict(spec,basis=basis[:,:rank],matrix=mat,readout=readout,
                             label=f'd{degree}-r{rank}-reg{ridge}')
            try:
                with np.errstate(over='ignore',invalid='ignore'):
                    score = mse(predict(candidate,model,d['val'],d['t'],d['p'],d.get('q',Q)),d['val'],d['p'])
            except (ArithmeticError,np.linalg.LinAlgError,ValueError):
                score = float('inf')
            records.append((candidate['label'],score))
            if collect is not None and np.isfinite(score):
                collect.append((score,candidate))
            if score<d['score']:
                d.update(best=candidate,score=score)
    return records


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    states = {(c,s):prepare(c,s) for c in CASES for s in SEEDS}
    stalls = 0
    start = monotonic()
    with (out/'validation.csv').open('w',buffering=1) as handle:
        writer = csv.writer(handle)
        writer.writerow(['case','seed','candidate','validation_mse'])
        for (c,s),d in states.items():
            writer.writerow([c,s,'original',d['score']])
        for degree in DEGREES:
            gains = []
            for (c,s),d in states.items():
                prior = d['score']
                for label,score in search(d,degree):
                    writer.writerow([c,s,label,score])
                gains.append(1-d['score']/prior)
            gain = float(np.median(gains))
            stalls = stalls+1 if gain<.03 else 0
            line = f'degree={degree} median_relative_gain={gain:.5f} stalls={stalls}/3 elapsed={monotonic()-start:.1f}s'
            print(line,flush=True)
            with (out/'progress.log').open('a') as log:
                log.write(line+'\n')
            if stalls>=3:
                break
    results = []
    for (c,s),d in states.items():
        end,cut,lo,hi = CASES[c]
        initial = np.random.default_rng(200000+s).uniform(lo,hi,size=(96,len(lo)))
        truth = trajectories(c,initial,d['t'],Q,4)
        p = d['p']
        def get(spec):
            return predict(spec,d['model'],truth,d['t'],p)
        original,new = get(d['original']),get(d['best'])
        folder = out/c/f'seed-{s}'
        folder.mkdir(parents=True)
        np.savez_compressed(folder/'forecast.npz',truth=truth,original=original,calibrated=new,
                            time=d['t'],prefix=p)
        np.savez(folder/'calibration.npz',**d['best'])
        results.append(dict(case=c,seed=s,original_val=d['initial_score'],calibrated_val=d['score'],
                            original=mse(original,truth,p),calibrated=mse(new,truth,p),
                            selected=d['best']['label']))
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'calibration')
    torch.set_num_threads(1)
    with torch.no_grad():
        run(parser.parse_args().output)
