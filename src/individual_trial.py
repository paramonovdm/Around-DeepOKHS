"""Paired comparison of global and individual forecasts on independent trajectories."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from individual_modes import IndividualForecast, errors
from modal_pool import ADDED, POOL, ROOT
from individual_predict import physical_encoder, save_model
from select_space import datasets


def prepare(case, seed, offset):
    matrix, q, t, _, start, x, z = datasets(case, seed, offset, initial_features_only=True)
    far = t >= start-1e-10
    initial = [arr[:, 0].copy() for arr in x]
    output = [arr[:, far].copy() for arr in x]
    encode = physical_encoder(case, seed, initial[0], z[0][:, 0])
    model = IndividualForecast.from_history(matrix, q, t[far], encode, initial[0], output[0])
    return model, initial, output, t[far], z[0][:, 0]


def trial(case, seed, offset, folder, version):
    model, initial, output, times, training_features = prepare(case, seed, offset)
    if version != 'pilot':
        model.tune(initial[0], output[0], initial[1], output[1])
        save_model(folder/'models'/case/f'{seed}.npz', model, case, seed, times,
                   initial[0], output[0], training_features)
    predictions, full = model.candidates(initial[2])
    selections = {rule: model.indices(rule, initial[2], predictions, full)
                  for rule in ('fixed', 'modal', model.rule)}
    # All deployed selections are locked above. Test continuations enter here.
    losses = errors(predictions, output[2])
    rows = np.arange(len(losses))
    best = np.argmin(losses, axis=1)
    full_loss = np.mean((full-output[2])**2, axis=(1,2))
    target_dir = folder/case
    target_dir.mkdir(exist_ok=True)
    pair_ids = np.array([list(pair) if len(pair)==2 else [pair[0],-1] for pair in model.pairs])
    np.savez_compressed(target_dir/f'{seed}.npz', initial=initial[2], pair_ids=pair_ids,
                        eig=model.eig, mse=losses, oracle=best, fixed=selections['fixed'],
                        modal=selections['modal'], selected=selections[model.rule], full=full_loss)
    if case == 'stuart_landau' and seed == 53:
        np.savez_compressed(target_dir/'examples.npz', times=times, observed=output[2],
                            fixed=predictions[rows,selections['fixed']],
                            selected=predictions[rows,selections[model.rule]])
    record = dict(case=case, seed=seed, candidates=len(model.pairs), rule=model.rule,
                  fixed=losses[rows,selections['fixed']].mean(), modal=losses[rows,selections['modal']].mean(),
                  selected=losses[rows,selections[model.rule]].mean(), oracle=losses[rows,best].mean(),
                  full=full_loss.mean())
    return record


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--version', choices=['pilot','refined'], required=True)
    p.add_argument('--offset', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    jobs = [(c,s) for c in POOL for s in (range(18100,18116) if c in ADDED else (41,53,67))]
    tic = monotonic()
    with (args.output/'scores.csv').open('w', buffering=1) as f:
        for n,(case,seed) in enumerate(jobs,1):
            row = trial(case, seed, args.offset, args.output, args.version)
            if n == 1:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            elapsed = monotonic()-tic
            print(f'{n}/{len(jobs)} {case} {seed} elapsed {elapsed:.0f}s ETA {elapsed*(len(jobs)-n)/n:.0f}s',flush=True)
