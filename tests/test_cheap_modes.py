import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cheap_modes import design, pair_moments, representative_times, select_sampled_pair
from modal_pool import choices
from stress_modes import run


class CheapModeSelection(unittest.TestCase):
    def test_joint_score_matches_direct_regression(self):
        rng = np.random.default_rng(270)
        eig = np.array([-.1, -.2, -.7, -.2+.8j, -.2-.8j])
        z = rng.normal(size=(48, 7, 5)).astype(complex)
        z[..., 3] += 1j * rng.normal(size=(48, 7))
        z[..., 4] = z[..., 3].conj()
        for choice in choices(eig):
            y = design(z, choice, eig) @ rng.normal(size=(2, 3))
            y += .2 * rng.normal(size=y.shape)
            loss = {}
            for ids in choices(eig):
                a = design(z, ids, eig).reshape(-1, 2)
                target = y.reshape(-1, 3)
                fit = np.linalg.lstsq(a, target, rcond=None)[0]
                loss[ids] = np.sum((target - a @ fit)**2)
            self.assertEqual(pair_moments(eig, z, y), min(loss, key=loss.get))
            scaled = z * [1e-4, 2, .3, 2j, -2j]
            self.assertEqual(pair_moments(eig, scaled, y), choice)

    def test_sampling_and_forecast_with_only_historical_sampled_outputs(self):
        eig = np.array([-.2+.8j, -.2-.8j, -1.])
        t = np.linspace(0, 9, 91)
        flow = np.exp(t[:, None] * eig)
        indices, weights = representative_times(flow)
        self.assertTrue(3 < len(indices) < len(t))
        self.assertAlmostEqual(sum(weights), 1.)
        rng = np.random.default_rng(33)
        a = rng.normal(size=30) + 1j*rng.normal(size=30)
        z0 = np.column_stack([a, a.conj(), rng.normal(size=30)])
        y = (z0[:, None, 0]*flow[:, 0]).real[..., None]
        ids, c = select_sampled_pair(eig, z0[:-1], flow[indices], y[:-1, indices], weights)
        np.testing.assert_allclose(design(z0[-1: , None]*flow, ids, eig) @ c,
                                   y[-1:], atol=1e-13)
        with self.assertRaises(ValueError):
            select_sampled_pair(eig, z0[:-1], flow[indices], y[:-1], weights)

    def test_redundant_real_directions(self):
        with self.assertRaises(ValueError):
            pair_moments(np.array([-.1, -.1]), np.ones((5, 3, 2)), np.ones((5, 3, 1)))

    def test_stress_regressions(self):
        for case in ('cancellation', 'aliasing'):
            r = {x['rule']: x['nmse'] for x in run(21300, case)}
            self.assertLess(r['adaptive'], r['greedy3']*.6)
            self.assertLess(r['adaptive'], r['pairs_full']*1.02 + 1e-25)

    def test_diagonal_population_energy_with_weighted_multioutput(self):
        from cheap_modes import independent_real_scores
        # Hadamard signs give exactly diagonal empirical second moments.
        signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        flow = np.array([[1., 1.], [.8, .2]])
        readout = np.array([[1., -2.], [3., .5]])
        weights = np.array([1., 3.])
        contributions = (signs[:, None, :, None] * flow[None, :, :, None]
                         * readout[None, None])
        scores = independent_real_scores(np.ones(2), flow, readout, weights)
        np.testing.assert_allclose(scores, np.average(
            (contributions**2).sum(axis=-1).mean(axis=0), weights=weights, axis=0))
        total = np.sum(contributions, axis=2)
        self.assertAlmostEqual(sum(scores), np.average(
            (total**2).sum(axis=-1).mean(axis=0), weights=weights))
