import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from joint_okhs import calibrated_model, flow, TrainingBatch
from joint_trial import inputs
from refine_modes import predict_prefix


class JointTraining(unittest.TestCase):
    def test_flow_finite_difference_with_complex_and_repeated_spectrum(self):
        times = torch.tensor([0., .1, 1.4], dtype=torch.float64)
        for matrix in [[[-.2, 1., .3], [-.7, -.1, 0.], [0., 0., -2.]],
                       [[-.5, 0.], [0., -.5]]]:
            a = torch.tensor(matrix, dtype=torch.float64, requires_grad=True)
            # A generic direction keeps a complete eigenbasis under perturbation.
            direction = torch.arange(1, a.numel()+1, dtype=a.dtype).reshape_as(a)
            weight = torch.linspace(.1, 1., len(times)*a.numel(), dtype=a.dtype).reshape(-1,*a.shape)
            def objective(x):
                return (flow(x, times)*weight).sum()
            gradient, = torch.autograd.grad(objective(a), a)
            h = 1e-6
            finite = (objective(a+h*direction)-objective(a-h*direction))/(2*h)
            torch.testing.assert_close((direction*gradient).sum(), finite, rtol=1e-6, atol=1e-8)

    def test_initial_prediction_matches_full_calibration_and_ignores_hidden_future(self):
        case, seed = 'pendulum', 41
        x, _, t = inputs(case, seed)
        observed = x[:3,t<=2.]
        model = calibrated_model(case, seed)
        expected = predict_prefix(case, seed, observed, t)
        with torch.no_grad():
            actual = model.predict(torch.from_numpy(observed),torch.from_numpy(t)).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)
        self.assertEqual(actual.shape, x[:3].shape)
        with self.assertRaises(ValueError):
            model.predict(torch.from_numpy(x[:3,:0]),torch.from_numpy(t))

    def test_forecast_gradient_reaches_encoder_matrix_and_both_maps(self):
        case, seed = 'van_der_pol', 53
        x, _, t = inputs(case, seed)
        model = calibrated_model(case, seed)
        batch = TrainingBatch(x[:6], t, 2., model)
        batch.losses(model,'joint')[0].backward()
        for param in (model.matrix, model.initial_map, model.readout, model.shifts[0]):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm().item(),0.)
        self.assertTrue(all(p.grad is None for p in model.net.parameters()))
        direction = torch.eye(len(model.matrix),dtype=torch.float64)
        analytic = (model.matrix.grad*direction).sum().item()
        with torch.no_grad():
            original = model.matrix.clone()
            def at(offset):
                model.matrix.copy_(original + offset*direction)
                return batch.losses(model,'maps')[0].item()
            h = 1e-6
            numeric = (at(h)-at(-h))/(2*h)
        np.testing.assert_allclose(analytic,numeric,atol=1e-8,rtol=1e-4)

    def test_initial_objective_depends_only_on_start_and_future(self):
        case, seed = 'logistic', 53
        x, _, t = inputs(case, seed)
        model = calibrated_model(case, seed)
        batch = TrainingBatch(x[:4].copy(), t, 1., model)
        direct = batch.losses(model, 'initial')[0]
        corrected = batch.losses(model, 'joint')[0]
        batch.x[:,1:batch.n] += .15
        torch.testing.assert_close(direct, batch.losses(model, 'initial')[0])
        self.assertFalse(torch.isclose(corrected, batch.losses(model, 'joint')[0]))
        batch.losses(model, 'initial')[0].backward()
        self.assertGreater(model.shifts[0].grad.norm().item(), 0.)

    def test_saved_joint_forecasts_and_validation_checkpoints(self):
        from joint_okhs import predict_joint, ROOT
        from joint_trial import JOBS, VARIANTS
        import json
        for case, seed in JOBS:
            folder = ROOT/'results'/'joint'/case/str(seed)
            with self.subTest(case=case, seed=seed):
                for variant in VARIANTS:
                    path = folder/variant
                    hist = np.genfromtxt(path/'history.csv', delimiter=',', names=True, ndmin=1)
                    best = hist[np.argmin(hist['validation_mse'])]
                    chosen = json.loads((path/'fit.json').read_text())
                    self.assertEqual(chosen['iteration'], best['iteration'])
                    self.assertAlmostEqual(chosen['validation'], best['validation_mse'], places=15)
                with np.load(folder/'fresh.npz') as data:
                    known = data['truth'][:5, data['prefix']]
                    y = predict_joint(case,seed,known,data['time'],folder/'joint'/'weights.pt')
                    np.testing.assert_allclose(y, data['joint'][:5], rtol=1e-8, atol=1e-10)
