import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from modal_pool import choices,compare,coordinates,known_data


class ModalPool(unittest.TestCase):
    def test_complex_pair_is_indivisible(self):
        eig=np.array([-.2+1j,-.2-1j,-1.,-2.])
        self.assertEqual(set(choices(eig)),{(0,),(2,3)})
        y=np.array([[2+3j,2-3j,5,7]])
        np.testing.assert_array_equal(coordinates(y,(0,)),[[2,3]])

    def test_matched_amplitude_control(self):
        a,_,_,_,_,x,_=known_data('balanced_energy',18103)
        b,_,_,_,_,y,_=known_data('fast_energy',18103)
        np.testing.assert_array_equal(a,b)
        for before,after in zip(x,y):
            np.testing.assert_allclose(after,before*[1,1,80,80])
        def winner(case):
            return min(compare(case,18103),key=lambda r:r['test_pred'])['pair']
        self.assertEqual(winner('balanced_energy'),'0-1')
        self.assertEqual(winner('fast_energy'),'2-3')

    def test_oracle_reconstruction_matches_propagation(self):
        for case,count in [('heat5',10),('damped_pair',2),('cubic_sensor',6)]:
            rows=compare(case,18104)
            self.assertEqual(len(rows),count)
            for row in rows:
                np.testing.assert_allclose(row['test_late_rec'],row['test_pred'],rtol=1e-12)
