import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spectral_trial import EIG, fit_generator, prediction, response


class SpectralTrial(unittest.TestCase):
    def test_hidden_generator_recovery_and_forecast(self):
        rng = np.random.default_rng(17)
        v = np.linalg.qr(rng.normal(size=(6,6)))[0]
        t = np.linspace(0,2,101)
        samples = rng.normal(size=(32,6))
        x = (samples[:,None]*response(t,EIG,.8))@v.T
        a = (v*EIG)@v.T
        estimated = fit_generator(x,t,.8)
        self.assertLess(np.linalg.norm(estimated-a)/np.linalg.norm(a),.001)
        # Full ambient rank reconstructs the exact solution from x(0).
        pred = prediction(a,v,x,x[:,0],t,.8)
        np.testing.assert_allclose(pred,x,atol=1e-12)

    def test_equal_closure_distinct_energy(self):
        a = np.diag(EIG)
        basis = np.eye(6)
        for b in (basis[:,:2],basis[:,-2:]):
            np.testing.assert_array_equal(a@b,b@(b.T@a@b))
        # Analytic expected full-state error for isotropic initial conditions.
        energy = response(np.array([6.]),EIG,.8)[0]**2
        self.assertLess(sum(energy[2:]),sum(energy[:-2]))
