"""Regression tests for modal amplitudes, including the held-out experiment."""
import csv
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from amplitude_modes import scores,checked_scores,pair_inputs,GLOBAL,RULES
from amplitude_trial import DEFAULT,BANKS,JOBS,OLD,SPLITS,METHODS,ROOT,data,four_bank
from dynamics import CASES,trajectories
from calibrate import Q
from utility_predict import load


class TestAmplitude(unittest.TestCase):
    def test_phase_and_independent_modes(self):
        a = np.array([[[3.,4.]],[[3.,4.]]])
        blocks = np.array([[0,0],[0,1]])
        h = np.array([[[[4.],[-3.]], [[1.],[2.]], [[2.],[0.]]]]*2)
        v = checked_scores(a,h,blocks,a,np.ones((2,2),bool))
        np.testing.assert_allclose(v['amplitude'][:,0],[25,25])
        np.testing.assert_allclose(v['initial'][:,0],[0,288])
        np.testing.assert_allclose(v['energy'][:,0],[(121+36)/2,(9+64+36)/2])
        np.testing.assert_allclose(v['rms'][:,0],[1.,2.])
        with self.assertRaises(ValueError):
            scores(a,h,blocks,a,np.array([[True,False],[True,True]]))

    def test_units_leave_predictions_unchanged(self):
        a = np.array([[[2.]],[[1.]]])
        h = np.ones((2,3,1,1))
        b = np.array([[0],[1]])
        scale = np.array([[.1],[10.]])
        original = scores(a,h,b,a,b>=0,scale)
        new = scores(a*scale[:,None],h/scale[:,None,:,None],b,a*scale[:,None],b>=0)
        self.assertNotEqual(original['amplitude'].argmax(),new['amplitude'].argmax())
        for k in ['initial','energy','rms']:
            np.testing.assert_allclose(original[k],new[k])

    def test_all_common_models_from_prefix(self):
        for c,s in JOBS:
            x,v,t = data(c,s,BANKS)
            n = int(sum(t<=CASES[c][1]+1e-12))
            bank = four_bank(c,s,'common',x,v,t,n)
            with np.load(DEFAULT/'common'/c/str(s)/'new.npz') as f:
                y = trajectories(c,f['x0'][:12],t,Q,4)
                obs = y[:,:n].copy()
                paths,vals = bank.run(obs)
                vals.update(bank.from_encoder(obs[:,0]))
                for key in RULES+GLOBAL:
                    np.testing.assert_array_equal(vals[key].argmax(0),f[key][:12])
                np.testing.assert_allclose(((paths-y[:,n:])**2).mean((2,3)),f['mse'][:,:12],
                                           rtol=1e-7,atol=1e-14)
                with self.assertRaises(ValueError):
                    bank.predict(y)
                with self.assertRaises(ValueError):
                    bank.predict(obs*np.nan)

    def test_qr_change_of_basis_and_exclusion_of_core(self):
        c,s = 'van_der_pol',109
        x,v,t = data(c,s,BANKS)
        n = int(sum(t<=CASES[c][1]+1e-12))
        bank = four_bank(c,s,'common',x,v,t,n)
        obs = v[:,:n]
        paths,vals = bank.run(obs)
        a = (bank.coefficients(obs)@bank.r).numpy()
        parts = np.einsum('pbi,ptid->pbitd',a,bank.response)
        np.testing.assert_allclose(parts.sum(2)[:,:,1:],paths,rtol=1e-9,atol=1e-11)
        for i,mask in enumerate(bank.keep):
            self.assertEqual(mask.sum(),2)
            total = np.zeros(len(obs))
            for block in np.unique(bank.blocks[i,mask]):
                signal = parts[i][:,bank.blocks[i]==block].sum(1)
                total += (signal[:,1:]**2).sum(-1).mean(1)
            np.testing.assert_allclose(total,vals['energy'][i])
        y,ids = bank.predict(obs,'energy')
        idx = vals['energy'].argmax(0)
        np.testing.assert_array_equal(ids,bank.ids[idx])
        np.testing.assert_allclose(y,paths[idx,np.arange(len(obs))])

    def test_pair_energy_matches_existing_implementation(self):
        for c in CASES:
            u,_ = load(ROOT/'results'/'utility'/'new'/c/'41_model.npz')
            x0 = u.initial[:8]
            new = checked_scores(*pair_inputs(u,x0))
            old = u.controls(x0)['energy_score'](0)
            np.testing.assert_allclose(new['energy'].T/x0.shape[-1],old,rtol=1e-8,atol=1e-12)

    def test_all_paired_metrics(self):
        with (DEFAULT/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        lookup = {(r['bank'],r['case'],int(r['seed']),r['split'],r['method']):r for r in rows}
        self.assertEqual(len(rows),len(lookup))
        seen,starts = 0,{}
        for c,s in JOBS:
            for kind in ('common','free','neutral')+(('pair',) if s in OLD else ()):
                for split in SPLITS:
                    with np.load(DEFAULT/kind/c/str(s)/(split+'.npz')) as f:
                        np.testing.assert_array_equal(starts.setdefault((c,split),f['x0']),f['x0'])
                        loss = f['mse']
                        self.assertEqual(loss.shape,(len(f['candidates']),512))
                        self.assertTrue(np.isfinite(loss).all())
                        best = loss.min(0)
                        np.testing.assert_array_equal(loss[f['oracle'],np.arange(512)],best)
                        self.assertEqual(len(np.unique(f['fixed'])),1)
                        for m in METHODS+(() if kind=='pair' else GLOBAL):
                            r = lookup[kind,c,s,split,m]
                            e = loss.mean(0) if m=='random' else loss[f[m],np.arange(512)]
                            self.assertEqual(float(r['mse']),e.mean())
                            self.assertEqual(int(r['near']),sum(e<=1.1*best))
                            seen += 1
        self.assertEqual(len(lookup),seen)
        for c in CASES:
            self.assertFalse(np.array_equal(starts[c,'new'],starts[c,'repeat']))
