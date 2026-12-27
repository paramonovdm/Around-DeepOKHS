"""Independent identities for noise propagation through the saved predictors."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from stability_check import ROOT,DeepOKHS,operators,differential


class Stability(unittest.TestCase):
    def setUp(self):
        self.model = DeepOKHS.load(ROOT/'results/ready/models/lotka-41.pt')
        self.x = np.load(ROOT/'results/joint/lotka/41/fresh.npz')['truth'][:1,:self.model.known]
        self.h,self.g,self.k,self.r,self.lam = operators(self.model,self.model.time)

    def test_regularized_inverse(self):
        np.testing.assert_allclose(self.k@self.h+self.r,np.eye(len(self.r)),atol=1e-9)
        self.assertLessEqual(np.linalg.norm(self.k,2),1/(2*np.sqrt(self.lam))+1e-9)
        self.assertLessEqual(np.linalg.norm(self.r,2),1+1e-9)

    def test_finite_perturbation(self):
        z = self.x+np.random.default_rng(121).normal(0,.02,self.x.shape)
        m = self.model.model
        with torch.no_grad():
            def prior(v):
                return (m.encode(torch.tensor(v[:,0]))@m.initial_map).numpy().ravel()
            delta = self.k@(z-self.x).ravel()+self.r@(prior(z)-prior(self.x))
        actual = self.model.predict(z)-self.model.predict(self.x)
        np.testing.assert_allclose(actual[0],self.g@delta,rtol=2e-7,atol=1e-9)

    def test_expected_error_with_nonzero_baseline(self):
        # +/- scaled basis vectors have zero mean and exactly sigma^2 I covariance.
        d = self.x.shape[-1]
        n = self.x.size-d
        sigma = .012
        noise = np.vstack([np.eye(n),-np.eye(n)])*np.sqrt(n)*sigma
        obs = np.repeat(self.x,2*n,axis=0)
        obs[:,1:] += noise.reshape(2*n,-1,d)
        target = np.arange(d)*.35
        base = self.model.predict(self.x)[0,-1]
        actual = np.mean((self.model.predict(obs)[:,-1]-target)**2)
        factor = np.linalg.norm(self.g[-1]@self.k[:,d:],'fro')**2/d
        self.assertAlmostEqual(actual,np.mean((base-target)**2)+sigma**2*factor,places=9)

    def test_worst_direction_on_single_state(self):
        root = ROOT/'results/primary/runs/pendulum-41'
        m = DeepOKHS.load(root/'fit/model.pt')
        _,g,k,r,_ = operators(m,m.time)
        x = np.array([.13,-.52])
        j = g[-1]@differential(m,x,k,r)
        _,s,vh = np.linalg.svd(j)
        e = 1e-5*vh[0]
        pair = np.stack([x+e,x-e])[:,None]
        y = m.predict(pair)
        np.testing.assert_allclose((y[0,-1]-y[1,-1])/2,j@e,atol=1e-10)
        self.assertAlmostEqual(np.linalg.norm(j@vh[0]),s[0],places=10)


if __name__=='__main__':
    unittest.main()
