"""Numerical checks of quadrature, solver and the modal forecast."""
import numpy as np
from scipy.special import gamma
from dynamics import trajectories
from operators import forecast, quadrature
from pymittagleffler import mittag_leffler

t = np.linspace(0.,1.,21)
q = .8
nodes, w = quadrature(np.ones((1,len(t),1)),t,t[1:],q,12,'cpu')
np.testing.assert_allclose(w.sum(1), t[1:]**q/gamma(q+1),rtol=1e-13)
x = trajectories('logistic',np.array([[.2]]),t,1.,8)
np.testing.assert_allclose(x[0,:,0],1/(1+4*np.exp(-1.5*t)),atol=5e-6)
initial = np.array([[.4,1.]])
matrix = np.array([[-2.,0.],[1.,-1.]])
e1,e2 = [mittag_leffler(-k*t**q,q,1).real for k in [2,1]]
truth = np.stack([initial[0,0]*e1 + initial[0,1]*(e2-e1),initial[0,1]*e2],axis=1)[None]
mask = t <= .3
pred = forecast(matrix,np.eye(2),initial,truth[:,mask],t,mask,q)
np.testing.assert_allclose(pred,truth,atol=1e-12)
print('Passed: Jacobi weights, logistic solver at q=1, fractional modal forecast.')
