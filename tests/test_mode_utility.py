import csv
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from individual_modes import errors
from utility_predict import load
from utility_trial import history, ROOT, RUNS, METHODS, CASES, SEEDS

OUT = ROOT/'results'/'utility'


class ModalUtility(unittest.TestCase):
    def test_templates_and_gain_identity(self):
        u,x,y,_,_,test,_,_ = history('lotka',41,'confirmation')
        self.assertEqual(set(map(len,u.model.pairs)),{1,2})
        test = test[:18]
        a = u.amplitudes(test)[1]
        pred = np.einsum('bpi,pitd->bptd',a,u.h)
        np.testing.assert_allclose(pred,u.model.candidates(test)[0],atol=1e-10)
        cubic = RBFInterpolator((x-u.center)/u.scale,y,kernel='cubic',degree=1,smoothing=1e-8)
        guide = cubic((test-u.center)/u.scale)
        gain = (guide**2).mean((1,2))[:,None]-errors(pred,guide)
        np.testing.assert_allclose(gain,u.scores(test),rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(u.controls(test)['utility'],gain,rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(gain,u.components(test).sum(-1),rtol=1e-7,atol=1e-9)
        _,forecast = u.forecast(test)
        np.testing.assert_allclose(forecast,pred[np.arange(len(test)),gain.argmax(1)],atol=1e-10)

    def test_reject_bad_initial_state(self):
        u,_ = load(OUT/'new'/'pendulum'/'41_model.npz')
        for x in ([np.nan,0.],[1.],[1.,1.,0.],np.ones((2,1,2))):
            with self.assertRaises(ValueError):
                u.forecast(x)

    def test_models_and_scores_on_all_series(self):
        for series,(_,n) in RUNS.items():
            root = OUT/series
            with (root/'scores.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),len(CASES)*len(SEEDS))
            for r in rows:
                case,seed = r['case'],r['seed']
                u,t = load(root/case/f'{seed}_model.npz')
                with np.load(root/case/(seed+'.npz')) as d:
                    self.assertEqual(d['mse'].shape,(n,len(u.model.pairs)))
                    np.testing.assert_array_equal(t,d['times'])
                    np.testing.assert_array_equal(u.scores(d['initial']).argmax(1),d['utility'])
                    np.testing.assert_array_equal(d['utility'],d['cubic'])
                    np.testing.assert_array_equal(d['oracle'],d['mse'].argmin(1))
                    for name in METHODS:
                        index = d[name]
                        self.assertTrue(np.all((index>=0)&(index<len(u.model.pairs))))
                        mse = d['mse'][np.arange(n),index].mean()
                        self.assertEqual(mse,float(r[name]))
                    if series in ('confirmation','repeat'):
                        with np.load(ROOT/'results'/'individual-modes'/series/case/(seed+'.npz')) as old:
                            np.testing.assert_array_equal(d['selected'],old['selected'])
                            np.testing.assert_allclose(d['mse'],old['mse'],rtol=1e-7,atol=1e-14)

    def test_training_projections_do_not_need_test_truth(self):
        path = OUT/'new_repeat'/'stuart_landau'/'53_model.npz'
        with np.load(path) as d:
            self.assertEqual(d['targets'].shape,(96,len(d['pairs']),2))
            self.assertEqual(d['initial'].shape,(96,2))
        u,_ = load(path)
        point = [-.36,.61]
        _,a = u.forecast(point)
        _,b = u.forecast([point,[1.,1.]])
        np.testing.assert_allclose(a[0],b[0],atol=1e-10)
