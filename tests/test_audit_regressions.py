import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dynamics import trajectories
from operators import modal_transfer
from select_space import select_invariant_space
from space_selection_report import summarize
from modal_pool import POOL


class AuditRegressions(unittest.TestCase):
    def test_fractional_solver_rejects_nonuniform_grid(self):
        with self.assertRaisesRegex(ValueError, 'uniform'):
            trajectories('logistic', np.array([[.3]]), np.array([0., .1, 1.]), .8, 2)

    def test_defective_generator(self):
        a = np.array([[-1., 1.], [0., -1.]])
        t = np.array([0., .5, 1.])
        truth = np.exp(-t[:, None, None]) * (np.eye(2) + t[:, None, None]*(a+np.eye(2)))
        np.testing.assert_allclose(modal_transfer(a, np.eye(2), t, 1.), truth, atol=1e-14)
        with self.assertRaisesRegex(ArithmeticError, 'eigenbasis'):
            modal_transfer(a, np.eye(2), t, .8)

    def test_zero_energy_in_inactive_window(self):
        x = np.random.default_rng(31).normal(size=(24,3))
        a = np.diag([-1., -2., -3.])
        y = x[:,:2]
        t = np.array([1.,2.])
        future = y[:,None]*np.exp(t[:,None]*[-1.,-2.])
        for w,initial,late in [(0.,y,np.zeros_like(future)),(1.,np.zeros_like(y),future)]:
            m = select_invariant_space(a,x,initial,late,t,1.,w)
            self.assertEqual(tuple(m['indices']), (0,1))
        with self.assertRaisesRegex(ValueError,'active target'):
            select_invariant_space(a,x,y,np.zeros_like(future),t,1.,.5)

    def test_misaligned_future_is_rejected_before_broadcasting(self):
        x = np.ones((16,2))
        with self.assertRaisesRegex(ValueError,'aligned'):
            select_invariant_space(-np.eye(2),x,x,np.ones((1,3,2)),np.arange(3),1.)

    def test_report_handles_pilot_rules_and_actual_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder/'choices.csv').open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['case','seed','n','goal','rule','loss','oracle','hit'])
                for case in POOL:
                    for goal in ['forecast','joint','reconstruct']:
                        for rule in ['trace','cv','val','energy']:
                            writer.writerow([case,1,2,goal,rule,1.,1.,1])
            summarize(folder)
            body = (folder/'REPORT.md').read_text()
            self.assertIn('12 из 12',body)
            self.assertNotIn('guarded',body)
