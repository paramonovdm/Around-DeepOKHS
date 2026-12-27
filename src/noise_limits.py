"""Input RMS limits for an exact first observation, checked via DeepOKHS.predict."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from noise_fit import JOBS, rng_for
from noise_trial import archive, clean_data
from stability_check import operators

STREAM = 122701
DRAWS = 32


def check(case, seed):
    model = archive(case, seed)
    _, grid, test, scale = clean_data(case, seed)
    m, d = model.known, len(scale)
    if m <= 1 or np.any(scale <= 0):
        raise ValueError("Need a history with positive channel scales")
    x = test[:, :m]
    _, g, k, _, _ = operators(model, grid)
    # Rows are future time/channel pairs, columns are all pairs after the start.
    w = (g.reshape(-1, g.shape[-1]) @ k[:, d:])
    w *= np.tile(scale, m - 1)[None, :] / np.tile(scale, len(g))[:, None]
    n_out, n_in = w.shape
    _, s, vt = np.linalg.svd(w, full_matrices=False)
    if not s[0] > 0:
        raise ValueError("Zero sensitivity: no finite threshold")
    iid_gain = np.linalg.norm(w, 'fro') / np.sqrt(n_out)
    worst_gain = s[0] * np.sqrt(n_in / n_out)
    # For 1% output RMS, the limits in percent of training SD are 1/gain.
    iid_pct, worst_pct = 1 / iid_gain, 1 / worst_gain
    assert worst_pct <= iid_pct * (1 + 1e-12)
    clean = model.predict(x, time=grid)

    def shifts(delta):
        observed = x.copy()
        observed[:, 1:] += delta * scale / 100
        error = (model.predict(observed, time=grid) - clean) / scale
        return 100 * np.sqrt(np.mean(error**2, axis=(1, 2)))

    direction = vt[0].reshape(m - 1, d) * np.sqrt(n_in) * worst_pct
    directed = np.concatenate([shifts(direction), shifts(-direction)])
    np.testing.assert_allclose(directed, 1, rtol=1e-5)
    rng = rng_for(case, seed, STREAM)
    random = np.concatenate([shifts(rng.normal(size=x[:, 1:].shape) * iid_pct)
                             for _ in range(DRAWS)])
    return dict(case=case, seed=seed, histories=len(x), n_in=n_in, n_out=n_out,
                iid_limit_pct=iid_pct, worst_limit_pct=worst_pct,
                iid_shift_pct=np.sqrt(np.mean(random**2)),
                iid_above_target_pct=100 * np.mean(random > 1),
                worst_max_abs_gap_pp=np.max(np.abs(directed - 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    rows = []
    for i, (case, seed) in enumerate(JOBS, 1):
        rows.append(check(case, seed))
        elapsed = time.monotonic() - started
        print(f'{i}/{len(JOBS)} {case} {seed} elapsed {elapsed:.1f}s '
              f'ETA {elapsed * (len(JOBS) / i - 1):.1f}s', flush=True)
    result = dict(target_shift_pct=1, rng_stream=STREAM, draws_per_history=DRAWS, rows=rows)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
