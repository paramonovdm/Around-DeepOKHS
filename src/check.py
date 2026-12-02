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

# Closed-form identities for the four added vector fields and trajectories.
from dynamics import field

point = np.array([[1., 2.]])
for name, expected in [('pendulum', [2.,-np.sin(1.)]),
                       ('van_der_pol',[2.,-1.]),
                       ('stuart_landau',[-6.,-7.])]:
    np.testing.assert_allclose(field(name,point)[0], expected)
quadratic = trajectories('quadratic',np.array([[.4]]),t,1.,8)
np.testing.assert_allclose(quadratic[0,:,0],2/(1+4*np.exp(-t)),atol=5e-6)
circle = trajectories('stuart_landau',np.array([[1.,0.]]),t,1.,16)
np.testing.assert_allclose(circle[0],np.stack([np.cos(t),np.sin(t)],axis=1),atol=1e-5)
for name in ['pendulum','van_der_pol']:
    np.testing.assert_array_equal(trajectories(name,np.zeros((1,2)),t,q,4),0.)
print('Passed: four added systems, including the unit-circle solution at q=1.')
