import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from calibrate import ROOT, raw_features, prepare, search, Q
from dynamics import CASES, trajectories
from joint_trial import JOBS, inputs
from polynomial_trial import load, FIXED, AUTO, REDUCED, SPLITS
from run import Model

OUTPUT = ROOT/'results'/'polynomials'


class PolynomialExperiment(unittest.TestCase):
    def test_quadratic_dictionary_has_constant_coordinates_and_interaction(self):
        x = np.array([[.2,-.4],[.8,.25]])
        spec = dict(degree=2,center=np.zeros(2),scale=np.ones(2))
        net = Model(2,6,24).double()
        a,b = x.T
        expected = np.column_stack([np.ones(len(x)),b,2*b*b-1,a,a*b,2*a*a-1])
        np.testing.assert_allclose(raw_features(x,net,spec)[:,:-6],expected)
        np.testing.assert_array_equal(raw_features(x,net,dict(degree=0)),
                                      raw_features(x,net,spec)[:,-6:])

    def test_pure_polynomial_fit_and_forecast_ignore_encoder(self):
        d = prepare('lotka',41)
        before,after = [],[]
        search(d,2,polynomial_only=True,collect=before)
        with torch.no_grad():
            for p in d['model'].encoder.parameters():
                p.zero_()
        search(d,2,polynomial_only=True,collect=after)
        self.assertGreater(len(before),0)
        self.assertEqual(len(before),len(after))
        for (u,a),(v,b) in zip(before,after):
            self.assertAlmostEqual(u,v,places=13)
            np.testing.assert_array_equal(a['matrix'],b['matrix'])
            self.assertFalse(np.any(a['basis'][-6:]))
        with self.assertRaises(ValueError):
            search(d,0,polynomial_only=True)

    def test_architectures_and_validation_minima(self):
        for case,seed in JOBS:
            folder = OUTPUT/case/str(seed)
            links = json.loads((folder/'models.json').read_text())
            self.assertEqual(set(links),set(FIXED+AUTO+REDUCED))
            for name in set(links.values()):
                path = folder/name
                h = np.genfromtxt(path/'history.csv',names=True,delimiter=',')
                best = json.loads((path/'fit.json').read_text())
                self.assertEqual(h[np.argmin(h['validation_mse'])]['iteration'],best['iteration'])
                self.assertEqual(h['validation_mse'].min(),best['validation'])
            for name in FIXED:
                with np.load(folder/links[name]/'spec.npz') as data:
                    self.assertEqual(data['matrix'].shape,(6,6))
                    self.assertEqual(int(data['degree']),int(name[-1]))
            with np.load(folder/links['net']/'spec.npz') as data:
                self.assertEqual(int(data['degree']),0)
            with np.load(folder/links['poly']/'spec.npz') as data:
                self.assertFalse(np.any(data['basis'][-6:]))

    def test_paired_metrics_and_common_inputs(self):
        with (OUTPUT/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        index = {(r['case'],int(r['seed']),r['split'],r['method'],r['stage']):float(r['mse'])
                 for r in rows}
        self.assertEqual(len(index),len(rows))
        self.assertEqual(len(index),len(JOBS)*len(SPLITS)*20)
        for case,seed in JOBS:
            _,_,lo,hi = CASES[case]
            for split,offset in SPLITS.items():
                with np.load(OUTPUT/case/str(seed)/(split+'.npz')) as f:
                    rng = np.random.default_rng(offset+list(CASES).index(case))
                    np.testing.assert_array_equal(f['x0'],rng.uniform(lo,hi,(512,len(lo))))
                    for method in FIXED+AUTO+REDUCED:
                        for stage in ('start','joint'):
                            err = f[method+'_'+stage]
                            self.assertEqual(err.shape,(512,))
                            self.assertTrue(np.isfinite(err).all() and np.all(err>=0))
                            self.assertEqual(err.mean(),index[case,seed,split,method,stage])

    @torch.no_grad()
    def test_prefix_forecasts_reproduce_saved_errors(self):
        case,seed = 'pendulum',41
        _,_,t = inputs(case,seed)
        past = t<=CASES[case][1]+1e-12
        with np.load(OUTPUT/case/str(seed)/'new.npz') as f:
            x = trajectories(case,f['x0'][:8],t,Q,4)
            for name in AUTO+FIXED+REDUCED:
                model = load(case,seed,OUTPUT,name)
                pred = model.predict(torch.tensor(x[:,past]),torch.tensor(t)).numpy()
                actual = np.mean((pred[:,~past]-x[:,~past])**2,axis=(1,2))
                np.testing.assert_allclose(actual,f[name+'_joint'][:8],atol=1e-12,rtol=1e-7)
