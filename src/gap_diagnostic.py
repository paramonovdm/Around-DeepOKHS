"""Paired error diagnostics on the three systems with a gap to the thesis table."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from individual_modes import polynomial_fit
from individual_predict import load_model
from modal_pool import ROOT
from refine_modes import predict_prefix
from select_space import datasets


def refit_scalar_amplitudes(model, initial, observed, new_initial, selected):
    """Same pair and time factors; estimate two amplitudes from x0 on historical data."""
    forecasts = []
    for ids in model.pairs:
        flow = model.flow[:, ids]
        basis = (flow.real if len(ids) == 2 else
                 np.column_stack((flow[:, 0].real, flow[:, 0].imag)))
        amplitudes = np.linalg.lstsq(basis, observed[:, :, 0].T, rcond=1e-10)[0].T
        mapping = polynomial_fit(initial, amplitudes, 3)
        forecasts.append((mapping(new_initial) @ basis.T)[:, :, None])
    return np.stack(forecasts, axis=1)[np.arange(len(new_initial)), selected]


def compare(case, seed, series, offset):
    src = ROOT/'results'/'individual-modes'/series
    model, grid, dimension = load_model(src/'models'/case/f'{seed}.npz')
    _, _, t, cut, start, x, _ = datasets(case, seed, offset, initial_features_only=True)
    far = t >= start-1e-10
    np.testing.assert_array_equal(grid, t[far])
    new_initial = x[2][:, 0]
    predictions, full = model.candidates(new_initial)
    selected = model.indices(model.rule, new_initial, predictions, full)
    rows = np.arange(len(new_initial))
    calibrated_initial = predict_prefix(case, seed, x[2][:, :1], t)[:, far]
    calibrated_prefix = predict_prefix(case, seed, x[2][:, t <= cut+1e-12], t)[:, far]
    scalar = None
    if dimension == 1:
        scalar = refit_scalar_amplitudes(model, x[0][:, 0], x[0][:, far],
                                         new_initial, selected)
    target = x[2][:, far]
    losses = np.mean((predictions-target[:, None])**2, axis=(2, 3))
    with np.load(src/case/f'{seed}.npz') as stored:
        np.testing.assert_array_equal(stored['selected'], selected)
        np.testing.assert_allclose(stored['mse'], losses, rtol=1e-8, atol=1e-15)
    return dict(case=case, series=series, seed=seed, pairs=len(model.pairs),
                selected=losses[rows, selected].mean(), oracle=losses.min(axis=1).mean(),
                full=np.mean((full-target)**2),
                calibrated_x0=np.mean((calibrated_initial-target)**2),
                calibrated_prefix=np.mean((calibrated_prefix-target)**2),
                same_pair_cubic_x0=np.mean((scalar-target)**2) if scalar is not None else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='') as out:
        writer = None
        for series, offset in [('confirmation', 12100000), ('repeat', 15100000)]:
            for case in ('logistic', 'quadratic', 'lotka'):
                for seed in (41, 53, 67):
                    row = compare(case, seed, series, offset)
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
