"""Paired joint Deep OKHS runs. Train and score are separate entry points."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from calibrate import CASES, SEEDS, Q, ROOT, source
from dynamics import trajectories
from joint_okhs import TrainingBatch, calibrated_model
from refine_modes import predict_prefix
from run import json_file

VARIANTS = ('maps', 'dynamics', 'closure', 'joint', 'initial')
JOBS = [(case, seed) for case in CASES for seed in SEEDS]


def inputs(case, seed):
    with np.load(source(case, seed)/'data.npz') as f:
        return f['train'], f['validation'], f['time']


def train_one(job):
    case, seed, variant, root, steps = job
    torch.set_num_threads(1)
    out = root/case/str(seed)/variant
    out.mkdir(parents=True,exist_ok=True)
    if (out/'fit.json').exists():
        return
    x, valid, t = inputs(case, seed)
    model = calibrated_model(case, seed)
    fit_joint(model, x, valid, t, case, seed, variant, out, steps)


def fit_joint(model, x, valid, t, case, seed, variant, out, steps=80, *, known=None, progress=False):
    """Fit a calibrated model on a named system or a supplied observation window."""
    cut = CASES[case][1] if known is None else t[known-1]
    batch = TrainingBatch(x, t, cut, model)
    if known is not None:
        batch.n = known
    val = torch.from_numpy(valid)
    for name, param in model.named_parameters():
        if name.startswith('net.'):
            continue
        trainable = {'projector':variant == 'joint',
                     'matrix':variant != 'maps',
                     'decoder':variant in ('closure','joint','initial'),
                     'shifts':variant in ('closure','joint','initial'),
                     'initial_map':variant != 'closure',
                     'readout':variant != 'closure'}
        param.requires_grad_(trainable[name.split('.')[0]])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.LBFGS(params, line_search_fn='strong_wolfe', max_iter=5,
                                  history_size=30, tolerance_change=1e-12)
    with torch.no_grad():
        objective = 'initial' if variant == 'initial' else 'joint'
        start = batch.losses(model,objective)
        scale = start.clone().clamp_min(1e-18)
        scale[2] = max(scale[2], 1e-4*batch.target.square().mean())
        weights = torch.tensor([1., .05, .05],dtype=torch.float64)/scale

    def closure():
        optimizer.zero_grad()
        loss = batch.losses(model,variant) @ weights
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite training objective')
        loss.backward()
        return loss

    best = float('inf')
    stale = 0
    begin = monotonic()
    with (out/'history.csv').open('w',buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(['iteration','train_mse','integral','reconstruction','validation_mse','seconds'])
        for iteration in range(0, steps+1, 5):
            if iteration:
                optimizer.step(closure)
            with torch.no_grad():
                pred = model.predict(val[:,:batch.n],batch.times)
                score = (pred[:,batch.n:]-val[:,batch.n:]).square().mean().item()
                losses = batch.losses(model,objective).tolist()
            writer.writerow([iteration,*losses,score,monotonic()-begin])
            if progress:
                elapsed = monotonic()-begin
                eta = f'{elapsed*(steps/iteration-1):.1f}s' if iteration else '...'
                print(f'joint {iteration}/{steps} elapsed={elapsed:.1f}s ETA~{eta} val={score:.5g}',flush=True)
            if score < best:
                best = score
                selected = iteration
                best_losses = losses
                stale = 0
                torch.save(model.state_dict(),out/'weights.pt')
            else:
                stale += 1
            if stale >= 5:
                break
    json_file(out/'fit.json',dict(case=case,seed=seed,variant=variant,iteration=selected,
                                  validation=best,initial=start.tolist(),final=best_losses))


def evaluate(job):
    case, seed, root = job
    torch.set_num_threads(1)
    _, _, t = inputs(case,seed)
    _,cut,lo,hi = CASES[case]
    prefix = t <= cut+1e-12
    folder = root/case/str(seed)
    old = ROOT/'results'/'calibration'/'forecast-aware-final'/case/f'seed-{seed}'
    with np.load(old/'forecast.npz') as data:
        truth, expected = data['truth'],data['refined']
        np.testing.assert_array_equal(data['prefix'],prefix)
    initial = np.random.default_rng(21600000+seed).uniform(lo,hi,(256,len(lo)))
    fresh = trajectories(case,initial,t,Q,4)
    rng = np.random.default_rng(23900000 + list(CASES).index(case))
    common = trajectories(case,rng.uniform(lo,hi,(1024,len(lo))),t,Q,4)
    result = []
    for split,values in [('original',truth),('fresh',fresh),('common',common)]:
        observed = values[:,prefix].copy()
        predictions = {'baseline':predict_prefix(case,seed,observed,t)}
        if split == 'original':
            np.testing.assert_allclose(predictions['baseline'],expected,rtol=1e-8,atol=1e-10)
        model = calibrated_model(case,seed)
        # Evaluate closure on smaller batches to bound peak quadrature memory.
        batches = np.array_split(values, max(1,len(values)//128))
        with torch.no_grad():
            for method in ('baseline',*VARIANTS):
                if method != 'baseline':
                    model.load_state_dict(torch.load(folder/method/'weights.pt',weights_only=True))
                pred = model.predict(torch.from_numpy(observed),torch.from_numpy(t)).numpy()
                if method == 'baseline':
                    np.testing.assert_allclose(pred,predictions['baseline'],rtol=1e-8,atol=1e-10)
                else:
                    predictions[method] = pred
                loss = np.mean((predictions[method][:,~prefix]-values[:,~prefix])**2)
                diagnostics = [TrainingBatch(part,t,cut,model).losses(model,'closure').tolist()
                               for part in batches]
                _, inv, rec = np.average(diagnostics, axis=0, weights=list(map(len,batches)))
                result.append(dict(case=case,seed=seed,split=split,method=method,
                                   mse=loss,integral=inv,reconstruction=rec))
        if split == 'common':
            errors = {k:np.mean((v[:,~prefix]-values[:,~prefix])**2,axis=(1,2))
                      for k,v in predictions.items()}
            np.savez_compressed(folder/'common.npz',x0=values[:,0],**errors)
        else:
            np.savez_compressed(folder/f'{split}.npz', time=t,prefix=prefix,truth=values,**predictions)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','score'])
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'joint')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True,exist_ok=True)
    jobs = [(c,s,v,root,80) for c,s in JOBS for v in VARIANTS]
    worker = train_one
    if args.action == 'score':
        for c,s,v,_,_ in jobs:
            if not (root/c/str(s)/v/'fit.json').is_file():
                parser.error(f'Incomplete training: {c} {s} {v}')
        jobs = [(c,s,root) for c,s in JOBS]
        worker = evaluate
    start = monotonic()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for count, values in enumerate(pool.map(worker,jobs),1):
            if values:
                rows.extend(values)
            elapsed = monotonic()-start
            print(f'{count}/{len(jobs)} {jobs[count-1][:2]} elapsed {elapsed:.1f}s '
                  f'ETA {elapsed*(len(jobs)/count-1):.1f}s',flush=True)
    if rows:
        with (root/'scores.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
