"""Recheck paired perturbations, saved aggregates and solver comparisons."""
import csv
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from noise_fit import DEFAULT,JOBS,ROOT,training
from noise_trial import Predictor,archive,clean_data,metrics,noise_arrays
from noise_reference import amplitude_output
from noise_external import DATA,DeepOKHS,STEP,modal_predictions


def rows(name):
    with (DEFAULT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


class NoiseTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(list((DEFAULT/'fits').glob('*/model.pt'))),231)
        for name,size in [('archive',672),('history',840),('single',168),('physical',126),
                          ('precision',84),('worst',84),('external',3000),('numerics',168),
                          ('boundary',23),('summary',56)]:
            self.assertEqual(len(rows(name)),size)
        self.assertTrue(all(float(r['difference'])==0 for r in rows('numerics')
                            if r['variant']=='base'))

    def test_paired_training(self):
        a,b,t,u = training('pendulum',41,0)
        for i,first in enumerate((a,b)):
            small = training('pendulum',41,1)[i]
            big = training('pendulum',41,5)[i]
            np.testing.assert_allclose(big-first,5*(small-first),atol=1e-14)
        np.testing.assert_array_equal(u,a.std((0,1)))

    def test_source_and_pairing(self):
        a,t,y,u = clean_data('lotka',41)
        x = y[:8,:41]
        z = dict(noise_arrays(x,u,a,'lotka',41))
        np.testing.assert_array_equal(z['all'],z['later']+z['first'])
        self.assertFalse(z['later'][:,:,0].any())
        self.assertFalse(z['first'][:,:,1:].any())
        for v in z.values():
            np.testing.assert_allclose(v[16:],-v[:16])
        np.testing.assert_array_equal((z['spike']!=0).sum(2),np.ones((32,8,2)))

    def test_direct_prediction_and_late_formula(self):
        for c in ('linear','quadratic','stuart_landau'):
            _,t,y,u = clean_data(c,67)
            m = archive(c,67)
            x = y[:4,:m.known]
            sim = Predictor(m,t)
            noise = np.random.default_rng(332).normal(size=x.shape)*u*.01
            p = sim(x+noise)
            np.testing.assert_allclose(p,m.predict(x+noise),atol=1e-7,rtol=1e-6)
            noise[:,0] = 0
            pred = (noise.reshape(len(x),-1)@sim.k.T)@sim.g.reshape(-1,len(sim.r)).T
            np.testing.assert_allclose(sim(x+noise)-sim(x),pred.reshape(p.shape),atol=1e-8)
            np.testing.assert_allclose(amplitude_output(sim,x,np.float64,'qr'),sim(x),atol=1e-7)

    def test_archive_and_empirical_noise(self):
        for c,s in JOBS:
            with np.load(DEFAULT/'draws'/f'archive-{c}-{s}.npz') as x, \
                 np.load(ROOT/'results'/'joint'/c/str(s)/'fresh.npz') as z:
                n = int(z['prefix'].sum())
                np.testing.assert_allclose(x['base_0'],z['joint'][:,n:],rtol=1e-6,atol=1e-7)
                np.testing.assert_array_equal(x['errors_0_0'][0],0)
        late = [r for r in rows('archive') if r['kind']=='later' and float(r['pct'])==1]
        self.assertEqual(len(late),21)
        for r in late:
            self.assertLess(abs(float(r['shift'])/float(r['theory_shift'])-1),.04)

    def test_single_measurement_original_units(self):
        root = DATA/'runs'/'pendulum-41'
        m = DeepOKHS.load(root/'fit'/'model.pt')
        z = np.load(root/'norm.npz')
        y = np.load(DATA/'input'/'pendulum.npz')['test']
        x = (y[:,0]-z['mu'])/z['std']
        labels = np.load(root/'selection.npz')
        pred = modal_predictions(m,x,STEP*np.arange(1,201),{k:labels['individual'+str(k)] for k in (2,4)})
        for k in (2,4):
            np.testing.assert_allclose(pred[k,'adaptive'][0],pred[k,'frozen'][0])
        g = pred[0,'omit_leading'][0]
        ref = [r for r in rows('external') if r['case']=='pendulum' and r['seed']=='41'
               and r['method']=='omit_leading' and r['h']=='200' and float(r['pct'])==0][0]
        self.assertAlmostEqual(np.mean((g*z['std']+z['mu']-y[:,1:])**2),float(ref['native_mse']),places=7)

    def test_boundary_and_success(self):
        b = rows('boundary')
        self.assertLess(float(b[-1]['input_pct']),float(b[0]['input_pct'])/1e6)
        self.assertGreater(float(b[-1]['adaptive']),40)
        self.assertLess(float(b[-1]['full']),1e-7)
        for r in b:
            self.assertGreater(min(float(r[k]) for k in ['left_margin','right_margin']),0)
        for seed,total in [(41,14),(53,13),(67,12)]:
            self.assertEqual(sum(float(r['success']) for r in rows('external') if
                                 r['group']=='ode' and int(r['seed'])==seed and float(r['pct'])==0),total)

    def test_metric_separates_baseline(self):
        y = np.zeros((2,3,1))
        base = y+1
        p = np.stack([base+.1,base-.1])
        r,shift,err = metrics(p,base,y,np.array([2.]))
        self.assertAlmostEqual(r['shift'],5)
        self.assertAlmostEqual(r['rmse'],50*np.sqrt(1.01))
        np.testing.assert_allclose(err-shift,.25)


if __name__=='__main__':
    unittest.main()
