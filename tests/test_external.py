"""Boundary, metric, archive and checkpoint checks for the two public benchmarks."""
import csv
import hashlib
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from extra_fit import (DEFAULT, ETT, HORIZONS, M4_IDS, SEEDS, TRAIN, VALID, END,
                       LOOKBACK, DeepOKHS, forecast, hourly, m4_inputs, ett_inputs, ett_data)
from extra_score import ett_windows, m4_errors, mase_scale, per_window


def records(name):
    with (DEFAULT/name).open() as f:
        return list(csv.DictReader(f))


class PublicBenchmarks(unittest.TestCase):
    def test_input_checksums(self):
        folder = DEFAULT/'input'
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            sha,path = line.split()
            self.assertEqual(hashlib.sha256((folder/path).read_bytes()).hexdigest(),sha)

    def test_m4_history(self):
        x = hourly(DEFAULT/'input'/'Hourly-train.csv')
        self.assertEqual(set(x),set(M4_IDS))
        for key in ('H1','H414'):
            history = x[key]
            a,b,obs,mu,sd = m4_inputs(history)
            np.testing.assert_allclose(obs[0,-1]*sd+mu,history[-6:][::-1])
            np.testing.assert_allclose(obs[0,:,0]*sd+mu,history[-20:])
            almost = history.copy()
            almost[int(.8*len(history)):] += 1e4
            np.testing.assert_array_equal(a,m4_inputs(almost)[0])
            with self.assertRaises(ValueError):
                m4_inputs(np.r_[history,0.])

    def test_competition_metrics(self):
        self.assertEqual(mase_scale(np.arange(94.)),24.)
        y = np.ones((2,48))
        p = np.stack([np.ones(48),np.zeros(48)])
        np.testing.assert_allclose(m4_errors(y,p,np.array([1,2])),[[0,0],[200,.5]])
        with self.assertRaises(ValueError):
            m4_errors(y,p[:,:-1],np.ones(2))
        with self.assertRaises(ValueError):
            mase_scale(np.ones(700))

    def test_m4_submission(self):
        x = hourly(DEFAULT/'input'/'Hourly-train.csv')
        y = hourly(DEFAULT/'input'/'Hourly-test.csv')
        pred = hourly(DEFAULT/'m4_submission.csv')
        for key in ('H1','H204','H414'):
            _,_,obs,mu,sd = m4_inputs(x[key])
            model = DeepOKHS.load(DEFAULT/'runs'/key/'41'/'fit'/'model.pt')
            np.testing.assert_allclose(forecast(model,obs,48)[0,:,0]*sd+mu,pred[key])
        scores = {r['model']:r for r in records('m4.csv')}
        self.assertAlmostEqual(float(scores['Naive2']['smape']),18.383,places=3)
        self.assertAlmostEqual(float(scores['118']['mase']),.893,places=3)
        info = scores['Deep OKHS']
        a,b = np.array([y[k] for k in M4_IDS]),np.array([pred[k] for k in M4_IDS])
        sm = np.mean(200*abs(a-b)/(abs(a)+abs(b)))
        ma = np.mean([np.mean(abs(y[k]-pred[k]))/mase_scale(x[k]) for k in M4_IDS])
        ref = scores['Naive2']
        self.assertAlmostEqual(float(info['owa']),.5*(sm/float(ref['smape'])+ma/float(ref['mase'])))
        self.assertEqual(len(records('m4_detail.csv')),4140)

    def test_ett_causality_and_dimensions(self):
        x = ett_data(DEFAULT/'input'/'ETTh1.csv')
        a,b,mu,sd,v,_ = ett_inputs(x[:VALID])
        self.assertEqual(a.shape,(32,126,6))
        self.assertEqual(b.shape,(12,126,6))
        altered = x.copy()
        altered[TRAIN:] += 500
        other = ett_inputs(altered[:VALID])
        for j,source in [(0,a),(2,mu),(3,sd),(4,v)]:
            np.testing.assert_array_equal(other[j],source)
        with self.assertRaises(ValueError):
            ett_inputs(x)
        for origin in (VALID,VALID+123,END-96):
            obs = ett_windows(x,np.array([origin]))[0]
            np.testing.assert_array_equal(obs,x[origin-LOOKBACK:origin])
            altered = x.copy()
            altered[origin:] += 42
            np.testing.assert_array_equal(obs,ett_windows(altered,np.array([origin]))[0])

    def test_ett_rolling_scores(self):
        summary = {(r['dataset'],int(r['horizon']),r['model']):r for r in records('ett.csv')}
        for name in ETT:
            with np.load(DEFAULT/(name+'_errors.npz')) as d, np.load(DEFAULT/(name+'_example.npz')) as first:
                for h in HORIZONS:
                    full = np.stack([d[f'{s}_{h}'] for s in SEEDS])
                    self.assertEqual(full.shape,(3,END-VALID-h+1,2))
                    self.assertTrue(np.isfinite(full).all())
                    r = summary[name,h,'Deep OKHS']
                    np.testing.assert_allclose(full.mean((0,1)),[float(r['mse']),float(r['mae'])])
                    first_err = per_window(first['truth'][None,:h],first['41'][None,:h])
                    np.testing.assert_allclose(first_err[0],full[0,0])
                    np.testing.assert_array_equal(first['daily'][:24],first['history'][-24:])

    def test_scipy_crosscheck(self):
        rows = records('ett_check.csv')
        self.assertEqual(len(rows),6)
        for r in rows:
            self.assertLess(float(r['max_abs_difference']),1e-6)
            self.assertEqual(int(r['windows']),2161)
