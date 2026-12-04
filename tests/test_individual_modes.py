import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from individual_modes import IndividualForecast, errors
from individual_predict import save_model, load_model, physical_encoder
from modal_pool import known_data


class IndividualSelection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1212)
        self.x = rng.normal(size=(144, 4))
        self.times = np.linspace(.1, 2., 7)
        self.eig = np.array([-.2, -.45, -1.2, -2.5])
        self.y = self.x[:, None]*np.exp(self.times[:, None]*self.eig)
        self.model = IndividualForecast.from_history(np.diag(self.eig), 1., self.times,
                            lambda x:x, self.x[:96], self.y[:96])

    def test_switch_and_prediction_from_one_state(self):
        initial = np.array([[1., 2., 0., 0.], [0., 0., 2., 4.]])
        winners, batch = self.model.forecast(initial)
        self.assertEqual(winners, [(0,1), (2,3)])
        for i in range(2):
            winner, single = self.model.forecast(initial[i])
            self.assertEqual(winner[0], winners[i])
            np.testing.assert_allclose(single[0], batch[i], atol=1e-12)

    def test_full_guide_matches_individual_oracle_for_exact_linear_output(self):
        test = self.x[96:]
        pred, full = self.model.candidates(test)
        selected = self.model.indices('modal',test,pred,full)
        np.testing.assert_array_equal(selected, errors(pred,self.y[96:]).argmin(axis=1))
        self.assertTrue(np.any(selected != self.model.common))

    def test_sensor_inverse_only_needs_physical_measurement(self):
        _,_,_,_,_,x,z = known_data('cubic_sensor',999)
        encode = physical_encoder('cubic_sensor',999,x[0][:,0],z[0][:,0])
        np.testing.assert_allclose(encode(x[2][:,0]), z[2][:,0], rtol=1e-7, atol=1e-7)

    def test_serialization_preserves_choices_for_all_guides(self):
        m = self.model
        m.tune(self.x[:96],self.y[:96],self.x[96:],self.y[96:])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'model.npz'
            for rule in ('fixed','modal',*m.teachers):
                m.rule = rule
                save_model(file,m,'balanced_energy',7,self.times,self.x[:96],self.y[:96],self.x[:96])
                copy, grid, dimension = load_model(file)
                self.assertEqual(dimension,4)
                np.testing.assert_array_equal(grid,self.times)
                a,p = m.forecast(self.x[96:])
                b,q = copy.forecast(self.x[96:])
                self.assertEqual(a,b)
                np.testing.assert_allclose(p,q)
