import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from modal_pool import known_data
from select_space import select_invariant_space,predict_selected,fit,moments


class TargetedSelection(unittest.TestCase):
    def test_modes_depend_on_output(self):
        a,q,t,_,late,x,z=known_data('balanced_energy',122)
        for col in [(0,1),(2,3)]:
            horizon=t>=late
            target=x[0][...,list(col)]
            model=select_invariant_space(a,z[0][:,0],target[:,0],target[:,horizon],
                                         t[horizon],q,1.)
            self.assertEqual(tuple(model['indices']),col)
            prediction=predict_selected(model,z[2][:,0],t)
            np.testing.assert_allclose(prediction,x[2][...,list(col)],atol=1e-11)

    def test_compact_solve_agrees_with_lstsq(self):
        rng=np.random.default_rng(3)
        f=rng.normal(size=(24,8,2))*[1e-3,1e3]
        y=rng.normal(size=(24,8,3))
        g,h,_=moments(f,y)
        expected=np.linalg.lstsq(f.reshape(-1,2),y.reshape(-1,3),rcond=None)[0]
        np.testing.assert_allclose(f@fit(g.sum(0),h.sum(0)),f@expected,atol=1e-12)
