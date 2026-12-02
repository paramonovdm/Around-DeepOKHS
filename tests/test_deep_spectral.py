import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from deep_spectral import Encoder, observe, propagation


class NonlinearObservation(unittest.TestCase):
    def test_exact_inverse_recovers_hidden_modes(self):
        rng=np.random.default_rng(19)
        u=rng.normal(size=(48,7,4))
        v=np.linalg.qr(rng.normal(size=(4,4)))[0]
        y=observe(u,v)@v.T
        y[...,0]-=1.2*y[...,2]**3
        y[...,1]+=1.2*y[...,3]**3
        np.testing.assert_allclose(y,u,atol=1e-12)

    def test_symmetry_and_initial_readout(self):
        model=Encoder(True)
        x=torch.tensor([[1.,2.,-1.,.5]])
        torch.testing.assert_close(model(-x),-model(x))
        c=np.array([[1.,2.,3.],[2.,-1.,-3.]])
        z=model(x).detach().numpy()
        pred=propagation(z,model.rates().detach().numpy(),c,np.array([0.,1.]))
        np.testing.assert_allclose(pred[:,0],z@c,atol=1e-12)
