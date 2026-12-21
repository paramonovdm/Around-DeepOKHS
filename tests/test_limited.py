import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from calibrate import ROOT,CASES
from joint_okhs import calibrated_model, TrainingBatch
from joint_trial import JOBS, inputs
from limited_okhs import Limited, groups, initialize, basis, load_model, predict_limited
from limited_diagnostics import whitened_error
from limited_trial import METHODS


class ReducedForecast(unittest.TestCase):
    def test_real_blocks(self):
        eig = np.array([1.,.4,2j,-2j,1j,-1j])
        self.assertEqual(set(groups(eig,2)),{(0,1),(2,),(4,)})
        self.assertEqual(set(groups(eig,4)),{(0,1,2),(0,1,4),(2,4)})

    def test_invariant_start_and_projection_gradient(self):
        for c,s,k in [('lotka',41,2),('logistic',53,4)]:
            x,v,t = inputs(c,s)
            n = int(np.sum(t<=CASES[c][1]+1e-12))
            base = calibrated_model(c,s)
            params,mse = initialize(base,x,v,t,n,k)
            model = Limited(base,params,False)
            p = basis(model.projector)
            torch.testing.assert_close(p.T@p,torch.eye(k,dtype=p.dtype))
            torch.testing.assert_close(base.matrix@p,p@model.matrix)
            y = model.predict(torch.tensor(v[:,:n]),torch.tensor(t))
            np.testing.assert_allclose((y[:,n:]-torch.tensor(v[:,n:])).square().mean().item(),mse)
            b = TrainingBatch(x[:4],t,CASES[c][1],model)
            loss = b.losses(model,'joint')[0]
            loss.backward()
            self.assertGreater(model.shifts[0].grad.norm(),0.)
            dp = model.projector.grad
            direction = dp/dp.norm()
            with torch.no_grad():
                p0 = model.projector.clone()
                def val(h):
                    model.projector.copy_(p0+h*direction)
                    return b.losses(model,'joint')[0].item()
                h = 1e-6
                np.testing.assert_allclose((val(h)-val(-h))/(2*h),dp.norm().item(),
                                           rtol=1e-4,atol=1e-8)

    def test_basis_independent_diagnostic(self):
        rng = np.random.default_rng(43)
        z,r = rng.normal(size=(2,160,2))
        a = np.array([[2.,.5],[.1,.2]])
        self.assertAlmostEqual(whitened_error(z,r),whitened_error(z@a,r@a),places=10)

    def test_selected_weights_and_prediction(self):
        root = ROOT/'results'/'limited'
        for c,s in JOBS:
            folder = root/c/str(s)
            full = len(calibrated_model(c,s).matrix)
            for method in METHODS:
                k = int(method[-1])
                if k>=full:
                    continue
                path = folder/method
                fit = json.loads((path/'fit.json').read_text())
                h = np.genfromtxt(path/'history.csv',delimiter=',',names=True)
                best = h[np.argmin(h['validation_mse'])]
                self.assertEqual(fit['iteration'],best['iteration'])
                self.assertEqual(fit['validation'],best['validation_mse'])
                m = load_model(c,s,path/'weights.pt')
                self.assertEqual(tuple(m.matrix.shape),(k,k))
                self.assertEqual(m.initial_map.shape,m.matrix.shape)
                with np.load(folder/'examples.npz') as f:
                    mask = f['past']
                    obs = f['truth'][:,:1] if m.direct else f['truth'][:,mask]
                    y = predict_limited(c,s,obs,f['time'],path/'weights.pt')
                    np.testing.assert_allclose(y[:,~mask],f[method],atol=1e-9,rtol=1e-7)
                    if m.direct:
                        with self.assertRaises(ValueError):
                            m.predict(torch.tensor(f['truth'][:,mask]),torch.tensor(f['time']))

    def test_paired_scores(self):
        root = ROOT/'results'/'limited'
        with (root/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),2*(21*10+16*2))
        for row in rows:
            path = root/row['case']/row['seed']/(row['split']+'.npz')
            with np.load(path) as d:
                err = d[row['method']]
                self.assertEqual(len(err),512 if row['split']=='new' else 256)
                self.assertTrue(np.isfinite(err).all())
                self.assertAlmostEqual(float(row['mse']),err.mean(),places=14)
