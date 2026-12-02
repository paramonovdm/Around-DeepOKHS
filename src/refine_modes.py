"""Forecast-aware calibration of initial amplitudes and output modes on training trajectories."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from pymittagleffler import mittag_leffler
from calibrate import CASES, SEEDS, Q, ROOT, prepare, raw_features, mse, predict, trajectories, source
from run import Model


def evolution(matrix,t):
    eig,vec = np.linalg.eig(matrix)
    factors = mittag_leffler(t[:,None]**Q*eig,Q,1)
    values = np.einsum('ij,tj,jk->tik',vec,factors,np.linalg.inv(vec))
    if not np.isfinite(values).all() or np.max(abs(values.imag))>1e-5*max(1.,np.max(abs(values))):
        raise ArithmeticError('Invalid modal evolution')
    return values.real


def fit_amplitude(evolution, readout, targets, prior, strength):
    design = (evolution@readout).transpose(0,2,1).reshape(-1,len(readout))
    residual = targets.reshape(len(targets),-1)-prior@design.T
    penalty = strength * max(1.,np.linalg.norm(design,2)**2)
    return prior + np.linalg.solve(design.T@design+penalty*np.eye(len(readout)),
                                  design.T@residual.T).T


def initial(spec, model, x):
    return raw_features(x[:,0],model,spec)@spec['basis']


def apply(steps, spec, model, x, prefix, params):
    c,b,anchor = params
    prior = initial(spec,model,x)@b
    amp = fit_amplitude(steps[prefix],c,x[:,prefix],prior,anchor)
    return np.einsum('bi,tij->btj',amp,steps@c)


@torch.no_grad()
def predict_prefix(case, seed, observed, time, root=ROOT/'results'/'calibration'):
    """Predict on a full grid starting at t=0, given only its observed prefix."""
    observed = np.asarray(observed,dtype=np.float64)
    time = np.asarray(time,dtype=np.float64)
    if (observed.ndim != 3 or observed.shape[2] != len(CASES[case][2])
            or time.ndim != 1 or not 0 < observed.shape[1] <= len(time)
            or time[0] != 0 or not np.all(np.diff(time)>0)):
        raise ValueError("Expected a batch of trajectories and increasing time grid from zero")
    model = Model(observed.shape[2],6,24).double().eval()
    model.load_state_dict(torch.load(source(case,seed)/'best.pt',weights_only=True))
    folder = Path(case)/f'seed-{seed}'
    with np.load(root/folder/'calibration.npz') as f:
        spec = dict(f)
        spec['degree'] = int(spec['degree'])
    with np.load(root/'forecast-aware-final'/folder/'params.npz') as f:
        c,b,anchor = f['readout'],f['initial_map'],float(f['anchor'])
    steps = evolution(spec['matrix'],time)
    prior = initial(spec,model,observed)@b
    amplitude = fit_amplitude(steps[:observed.shape[1]],c,observed,prior,anchor)
    return np.einsum('bi,tij->btj',amplitude,steps@c)


def run(root):
    out = root/'forecast-aware-final'
    out.mkdir()
    runs = {}
    for case in CASES:
        for seed in SEEDS:
            d = prepare(case,seed)
            with np.load(root/case/f'seed-{seed}'/'calibration.npz') as f:
                spec = dict(f)
                spec['degree'] = int(spec['degree'])
            steps = evolution(spec['matrix'],d['t'])
            z0 = initial(spec,d['model'],d['x'])
            c = spec['readout']
            b = np.eye(len(c))
            params = (c,b,1e-6)
            val = apply(steps,spec,d['model'],d['val'],d['p'],params)
            np.testing.assert_allclose(val,predict(spec,d['model'],d['val'],d['t'],d['p']),atol=1e-6,rtol=1e-6)
            runs[case,seed] = dict(d=d,spec=spec,steps=steps,z0=z0,c=c,b=b,params=params,
                                   score=mse(val,d['val'],d['p']),iteration=0,stalls=0)
    with (out/'validation.csv').open('w',buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(['iteration','case','seed','anchor','validation_mse'])
        for iteration in range(1,501):
            gains = []
            for (case,seed),r in runs.items():
                if r['stalls'] >= 5:
                    continue
                d,z,steps = r['d'],r['z0'],r['steps']
                c,b = r['c'],r['b']
                # Teacher amplitude uses full training trajectories only. Learn
                # its map from the encoded initial state, then fit physical output.
                teacher = fit_amplitude(steps,c,d['x'],z@b,1e-6)
                b = np.linalg.lstsq(z,teacher,rcond=1e-7)[0]
                propagated = np.einsum('bi,tij->btj',z@b,steps)
                c = np.linalg.lstsq(propagated.reshape(-1,len(c)),
                                    d['x'].reshape(-1,d['x'].shape[-1]),rcond=1e-7)[0]
                r.update(c=c,b=b)
                prior_score = r['score']
                for anchor in [1e-8,1e-6,1e-4,.01,1.]:
                    params = c,b,anchor
                    pred = apply(steps,r['spec'],d['model'],d['val'],d['p'],params)
                    score = mse(pred,d['val'],d['p'])
                    writer.writerow([iteration,case,seed,anchor,score])
                    if score<r['score']:
                        r.update(params=params,score=score,iteration=iteration)
                improvement = 1-r['score']/prior_score
                gains.append(improvement)
                r['stalls'] = r['stalls']+1 if improvement < .01 else 0
            gain = float(np.median(gains))
            finished = sum(r['stalls'] >= 5 for r in runs.values())
            with (out/'progress.log').open('a') as f_log:
                line = f'iteration={iteration} median_gain={gain:.6f} plateau_cases={finished}/{len(runs)}'
                print(line,flush=True)
                f_log.write(line+'\n')
            if finished == len(runs):
                break
    if finished != len(runs):
        raise RuntimeError("Some validation histories still improving at iteration limit")
    results = []
    for (case,seed),r in runs.items():
        d = r['d']
        _,_,lo,hi = CASES[case]
        x0 = np.random.default_rng(600000+seed).uniform(lo,hi,(128,len(lo)))
        truth = trajectories(case,x0,d['t'],Q,4)
        old = predict(d['original'],d['model'],truth,d['t'],d['p'])
        calibrated = predict(r['spec'],d['model'],truth,d['t'],d['p'])
        new = apply(r['steps'],r['spec'],d['model'],truth,d['p'],r['params'])
        folder = out/case/f'seed-{seed}'
        folder.mkdir(parents=True)
        np.savez_compressed(folder/'forecast.npz',time=d['t'],prefix=d['p'],truth=truth,
                            original=old,calibrated=calibrated,refined=new)
        c,b,anchor = r['params']
        np.savez(folder/'params.npz',readout=c,initial_map=b,anchor=anchor)
        results.append(dict(case=case,seed=seed,original=mse(old,truth,d['p']),
                            calibrated=mse(calibrated,truth,d['p']),refined=mse(new,truth,d['p']),
                            validation=r['score'],iteration=r['iteration']))
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'calibration')
    torch.set_num_threads(1)
    with torch.no_grad():
        run(parser.parse_args().root)
