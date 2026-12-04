"""Vary fast-mode amplitudes at fixed spectrum, readout, time grid and output."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from modal_pool import ROOT, factors
from cheap_modes import independent_real_scores


def sweep():
    eig = np.array([-.2, -.45, -1.2, -2.5])
    t = np.linspace(4., 8., 41)
    flow = factors(t, eig, .8)
    gain = np.mean(flow.real**2, axis=0)
    for seed in range(29100, 29124):
        rng = np.random.default_rng(seed)
        initial = rng.normal(size=(128, 4))
        for scale in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 40, 80):
            sigma = np.array([1., 1., scale, scale])
            energy = independent_real_scores(sigma**2, flow.real, np.eye(4))
            choice = tuple(sorted(np.argsort(-energy)[:2]))
            # Identity output: each retained mode reconstructs its own component.
            # Test scoring uses the realised full-state loss for all six masks.
            values = initial[:, None] * sigma * flow.real
            losses = {}
            for pair in combinations(range(4), 2):
                excluded = [i for i in range(4) if i not in pair]
                losses[pair] = np.sum(values[..., excluded]**2)/(values.size)
            best = min(losses, key=losses.get)
            yield dict(seed=seed, scale=scale, rule=' '.join(map(str, choice)),
                       oracle=' '.join(map(str, best)), mse=losses[choice],
                       minimum=losses[best], gains=' '.join(map(str, gain)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'cheap-modes'/'amplitude.csv')
    args = parser.parse_args()
    with args.output.open('x') as output:
        rows = sweep()
        first = next(rows)
        writer = csv.DictWriter(output, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
