"""Public full Deep OKHS workflow, export parity, and ordinary ODE support."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from deep_okhs import DeepOKHS, ROOT, JOBS
from joint_okhs import flow
from verify_ready import oscillator

READY = ROOT/'results'/'ready'


class ReadyTests(unittest.TestCase):
    def test_archived_predictions(self):
        for c,s in JOBS:
            m = DeepOKHS.load(READY/'models'/f'{c}-{s}.pt')
            with np.load(ROOT/'results'/'joint'/c/str(s)/'fresh.npz') as f:
                self.assertEqual(m.known,int(f['prefix'].sum()))
                np.testing.assert_array_equal(m.time,f['time'])
                y = m.predict(f['truth'][:,:m.known])
                np.testing.assert_allclose(y,f['joint'][:,m.known:],rtol=1e-8,atol=1e-10)

    def test_export_without_experiment_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = DeepOKHS.load(READY/'models'/'pendulum-53.pt')
            f = Path(tmp)/'model.pt'
            x = np.zeros((2,m.known,2))
            m.save(f)
            with self.assertRaises(FileExistsError):
                m.save(f)
            n = DeepOKHS.load(f)
            np.testing.assert_array_equal(m.predict(x),n.predict(x))

    def test_only_known_prefix_and_extended_horizon(self):
        m = DeepOKHS.load(READY/'check'/'ode'/'model.pt')
        t,y = oscillator()
        x = y[-4:,:21]
        pred = m.predict(x)
        self.assertLess(np.mean((pred-y[-4:,21:])**2),1e-6)
        for bad in (x[:0],x[0],x[:,:20],y[-4:],x[:,:,:1],x*np.nan,x+1j):
            with self.assertRaises(ValueError):
                m.predict(bad)
        for bad in (t*2,t[::-1],t[:21],t+1,np.r_[t,np.inf]):
            with self.assertRaises(ValueError):
                m.predict(x,time=bad)
        longer = m.predict(x,time=np.r_[t,4.1,4.2])
        np.testing.assert_allclose(longer[:,:-2],pred,atol=1e-10)
        self.assertEqual(longer.shape,(4,62,2))

    def test_ordinary_flow_and_gradient_with_jordan_block(self):
        a = torch.tensor([[-1.,1.],[0.,-1.]],dtype=torch.float64,requires_grad=True)
        t = torch.tensor([0.,.5,2.],dtype=a.dtype)
        f = flow(a,t,1.)
        torch.testing.assert_close(f[:,0,1],t*torch.exp(-t))
        self.assertTrue(torch.autograd.gradcheck(lambda z:flow(z,t,1.),(a,),fast_mode=True))

    def test_external_fit_orders_and_protection(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            t,y = oscillator()
            t,x,v = t[:24],y[:12,:24],y[12:16,:24]
            dtype = torch.get_default_dtype()
            rng = torch.get_rng_state()
            for q in (1.,.7):
                out = Path(tmp)/str(q)
                m = DeepOKHS.fit(x,v,t,8,out,q=q,epochs=2,steps=5,degree=1)
                self.assertEqual(torch.get_default_dtype(),dtype)
                self.assertTrue(torch.equal(torch.get_rng_state(),rng))
                saved = DeepOKHS.load(out/'model.pt')
                self.assertEqual(saved.model.q,q)
                np.testing.assert_array_equal(m.predict(v[:,:8]),saved.predict(v[:,:8]))
                with self.assertRaises(FileExistsError):
                    DeepOKHS.fit(x,v,t,8,out,q=q)

    def test_invalid_data_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fit'
            t,y = oscillator()
            for x,v,time,k,q in [(y,y,t,0,1.),(y,y,t,2,1.3),(y,y,t,2,0.),
                    (y,y[:-1,:-1],t,2,.8),(y[:0],y,t,2,1.),(y,y,t*0,2,1.),
                    (y,y*np.nan,t,2,.8),(y,y,t,len(t),.8)]:
                with self.assertRaises(ValueError):
                    DeepOKHS.fit(x,v,time,k,path,q=q)
            self.assertFalse(path.exists())
