import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from refine_modes import evolution, fit_amplitude


class Calibration(unittest.TestCase):
    def test_fractional_evolution_of_rotation_basis(self):
        from calibrate import Q
        from scipy.special import gamma
        # Independent matrix power series on a short interval.
        matrix = np.array([[-.3,.2],[-.6,-.1]])
        t = np.linspace(0,.8,13)
        expected = sum(t[:,None,None]**(Q*k)*np.linalg.matrix_power(matrix,k)/gamma(1+Q*k)
                       for k in range(25))
        np.testing.assert_allclose(evolution(matrix,t),expected,atol=1e-12)

    def test_amplitude_fit_uses_all_prefix_coordinates(self):
        matrix = np.array([[-.3,.7],[.2,-.4]])
        steps = evolution(matrix,np.linspace(0,2,16))
        c = np.array([[1.,.3],[-.2,1.]])
        true = np.array([[1.,-2.],[0.,3.]])
        y = np.einsum('bi,tij->btj',true,steps@c)
        fit = fit_amplitude(steps[:8],c,y[:,:8],true*0,1e-10)
        np.testing.assert_allclose(np.einsum('bi,tij->btj',fit,steps@c),y,atol=1e-8)
