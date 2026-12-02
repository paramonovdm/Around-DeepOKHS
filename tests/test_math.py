import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.special import erfcx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dynamics import CASES, trajectories
from operators import forecast, gram, quadrature, read, whitening
from run import Model


class Mathematics(unittest.TestCase):
    def test_half_order_linear_solution(self):
        t = np.linspace(0, 2, 41)
        initial = np.array([[.5], [-1.]])
        expected = initial[:, None, :] * erfcx(2*np.sqrt(t))[None, :, None]
        np.testing.assert_allclose(trajectories("linear", initial, t, .5, 4),
                                   expected, rtol=1e-12)

    def test_six_nonlinear_fields_at_integer_order(self):
        # Independent ordinary ODE solver and independent RHS for each case.
        fields = {
            "quadratic": lambda t,x: x*(1-x/2),
            "logistic": lambda t,x: 1.5*x*(1-x),
            "pendulum": lambda t,x: [x[1], -np.sin(x[0])],
            "lotka": lambda t,x: [x[0]*(1.5-x[1]), x[1]*(x[0]-1.2)],
            "van_der_pol": lambda t,x: [x[1], x[1]*(1-x[0]**2)-x[0]],
            "stuart_landau": lambda t,x: [(1-np.dot(x,x))*x[0]-x[1],
                                           (1-np.dot(x,x))*x[1]+x[0]],
        }
        self.assertEqual(set(fields) | {"linear"}, set(CASES))
        t = np.linspace(0, .5, 21)
        for case, rhs in fields.items():
            with self.subTest(case=case):
                x = np.array([.7, .4][:len(CASES[case][2])])
                ref = solve_ivp(rhs, (0,.5), x, t_eval=t, rtol=1e-11, atol=1e-13)
                np.testing.assert_allclose(trajectories(case,x[None],t,1.,16)[0],
                                           ref.y.T, atol=3e-6, rtol=0)

    def test_fractional_predictor_corrector_converges(self):
        # The nonlinear solver applied to f(x)=-2x has an exact q=1/2 solution.
        from unittest.mock import patch
        t = np.linspace(0,1,21)
        with patch("dynamics.field", side_effect=lambda name,x: -2*x):
            errors = []
            for refinement in (2,8):
                result = trajectories("manufactured", np.ones((1,1)), t,.5,refinement)
                errors.append(np.max(abs(result[0,:,0] - erfcx(2*np.sqrt(t)))))
        self.assertLess(errors[1], errors[0]/3)
        self.assertLess(errors[1], .002)

    def test_quadrature_on_nested_intervals(self):
        t = np.linspace(0,1,11)
        ends = np.array([.15,.6,1.])
        for q in (.25,.8,1.):
            with self.subTest(q=q):
                values = np.stack([t**k for k in range(4)], axis=-1)[None]
                nodes, weights = quadrature(values,t,ends,q,6,"cpu")
                got = torch.einsum("beqd,eq->bed",nodes,weights).numpy()[0]
                expected = np.stack([math.gamma(k+1)*ends**(q+k)/math.gamma(q+k+1)
                                     for k in range(4)],axis=-1)
                np.testing.assert_allclose(got,expected,rtol=1e-12)

    def test_block_gram_and_rank_deficiency(self):
        x = torch.tensor([[1,0],[2,3],[0,0],[-1,1],[2,1]],dtype=torch.float64)
        g = gram(lambda i,j:x[i]@x[j].T, len(x),"cpu",size=2)
        torch.testing.assert_close(g,x@x.T)
        b = whitening(g)
        self.assertEqual(b.shape, (5,2))
        np.testing.assert_allclose(b.T@g@b,np.eye(2),atol=1e-12)

    def test_discrete_forecast_and_prefix_estimation(self):
        t = np.arange(8)
        prefix = t<3
        initial = np.array([[1.,-2.],[3.,4.]])
        truth = initial[:,None,:]*np.array([.8,-.6])**t[:,None]
        got = forecast(np.diag([.8,-.6]),np.eye(2),initial*0,truth[:,prefix],
                       t,prefix,.8,discrete=True)
        np.testing.assert_allclose(got,truth,atol=1e-5)

    def test_complex_modes_form_real_rotation(self):
        t = np.linspace(0,2,21)
        p = t<=.5
        truth = np.stack([np.cos(t),np.sin(t)],axis=-1)[None]
        got = forecast(np.array([[0.,1.],[-1.,0.]]),np.eye(2),truth[:,0],
                       truth[:,p],t,p,1.)
        np.testing.assert_allclose(got,truth,atol=1e-12)

    def test_readout_and_identity_initialization(self):
        model = Model(2,4,8).double()
        x = torch.tensor([[1.,2.],[-3.,4.]],dtype=torch.float64)
        z = model.encoder(x)
        torch.testing.assert_close(z[:,:2],x)
        torch.testing.assert_close(z[:,2:],torch.zeros_like(x))
        torch.testing.assert_close(model.decoder(z),x)
        np.testing.assert_allclose(z.detach().numpy() @ read(z.detach().numpy(),x.numpy()),
                                   x.numpy(),atol=1e-12)
