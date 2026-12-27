"""User-level checks for primary benchmark data, saved forecasts and scoring."""
import csv
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from primary_data import energy, field
from primary_fit import DEFAULT, DeepOKHS, cases, mg_series, prepare, sample
from primary_score import baseline, deep, feedback, mse, r2, smape
from primary_modes import choices, options


def rows(name):
    with (DEFAULT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


class Primary(unittest.TestCase):
    def test_full_inventory(self):
        for name,n in [('ode',189),('noise',63),('drop',63),('dojo',45),('ham',9),('mg',30)]:
            jobs = cases(name)
            self.assertEqual(len(set(jobs)),n)
            for case,s in jobs:
                folder = DEFAULT/'runs'/f'{case}-{s}'
                self.assertTrue((folder/'fit'/'model.pt').is_file())
                self.assertTrue((folder/'forecast.npz').is_file())
        self.assertEqual(len(rows('modes')),828)

    def test_ode_holdout_and_r2(self):
        z = np.load(DEFAULT/'input'/'ode01.npz')
        x = sample(DEFAULT,'ode01',41)
        np.testing.assert_array_equal(x,z['train'])
        self.assertFalse(np.array_equal(x,z['test']))
        a,b,mu,std,k = prepare(x,'ode01')
        self.assertEqual((len(a),len(b),k),(12,1,1))
        np.testing.assert_allclose(mu,x[:,:100].mean((0,1)))
        np.testing.assert_allclose(b*std+mu,x[:,100:])
        y = np.array([[1.,0.],[-1.,0.],[0.,2.],[0.,-2.]])
        self.assertAlmostEqual(r2(y,y*[0,1]),.8)
        self.assertLess(r2(y,y*5),0)
        self.assertFalse(r2(y,y*np.nan)>.9)

    def test_reported_ode_scores(self):
        for g in ('ode','noise','drop'):
            deep_rows = [r for r in rows(g) if r['method']=='Deep']
            self.assertEqual(len(deep_rows),len(cases(g)))
            for r in deep_rows:
                folder = DEFAULT/'runs'/(r['case']+'-'+r['seed'])
                y = np.load(DEFAULT/'input'/('ode'+r['case'][-2:]+'.npz'))['test'][0]
                p = np.load(folder/'forecast.npz')['test_Deep'][0]
                v = r2(y,np.vstack([y[:1],p]))
                self.assertAlmostEqual(v,float(r['r2']))
                self.assertEqual(int(v>.9),int(r['success']))

    def test_exact_linear_control(self):
        x = np.array([[[1.],[2.],[4.],[8.]]])
        np.testing.assert_allclose(baseline(x,np.array([[3.]]),3,'DMD').ravel(),[6,12,24])
        self.assertTrue(np.isinf(mse(x,x*np.nan)))

    def test_hamiltonian_reference(self):
        for name in ('spring','pendulum','double'):
            z = np.load(DEFAULT/'input'/f'{name}.npz')
            x = z['test'][:,0]
            self.assertFalse((x[:,None]==z['train'][None,:,0]).all(-1).any())
            self.assertLess(np.ptp(energy(name,z['test']),axis=1).max(),1e-6)
            d = x.shape[1]//2
            grad = np.stack([(energy(name,x+e)-energy(name,x-e))/2e-6
                             for e in np.eye(2*d)*1e-6],axis=1)
            np.testing.assert_allclose(field(name,x),np.hstack([grad[:,d:],-grad[:,:d]]),atol=2e-8)

    def test_dojo_overlap_and_continuous_control(self):
        for seed in (41,53,67):
            x = sample(DEFAULT,'lv_256',seed)
            np.testing.assert_array_equal(x[:4],sample(DEFAULT,'lv_4',seed))
            z = np.load(DEFAULT/'input'/f'lv_{seed}.npz')['id']
            u = np.load(DEFAULT/'input'/f'continuous_{seed}.npy')
            for y,seen in [(z,32),(u,0)]:
                self.assertEqual((x[:,None,0]==y[None,:,0]).all(-1).any(0).sum(),seen)

    def test_reload_full_forecast(self):
        for case,key in [('pendulum','test'),('lorenz_256','ood')]:
            folder = DEFAULT/'runs'/f'{case}-41'
            model = DeepOKHS.load(folder/'fit'/'model.pt')
            z = np.load(folder/'norm.npz')
            name = 'lorenz_41' if case=='lorenz_256' else case
            y = np.load(DEFAULT/'input'/f'{name}.npz')[key]
            p = deep(model,y[:,0],y.shape[1]-1,z['mu'],z['std'])
            np.testing.assert_allclose(p,np.load(folder/'forecast.npz')[key+'_Deep'],rtol=1e-8,atol=1e-8)

    def test_neuro_feedback_and_split(self):
        class Echo:
            def predict(self,x,time):
                return x[:,-1:]+1
        np.testing.assert_array_equal(feedback(Echo(),np.arange(30.),4,0.,1.),[30,31,32,33])
        for r in rows('mg'):
            if r['h']!='750':
                continue
            i = int(r['seed'])
            y = mg_series(DEFAULT,i)
            self.assertEqual(int(r['offset']),int(i*37.5))
            np.testing.assert_array_equal(sample(DEFAULT,f'mg{i:02d}',i).ravel(),y[:751])
            p = np.load(DEFAULT/'runs'/f'mg{i:02d}-{i}'/'forecast.npz')[r['method']]
            self.assertEqual(len(p),750)
            self.assertAlmostEqual(smape(y[751:],p) if np.isfinite(p).all() else 200.,float(r['smape']))

    def test_real_blocks_and_individual_choice(self):
        cost = np.array([2,1,1])
        mask = options(cost,2)
        np.testing.assert_array_equal(mask@cost,[2,2])
        terms = np.array([[4,0,0],[0,2,2]],float)[:,:,None,None]
        a,b = choices(terms,mask,1)
        np.testing.assert_array_equal(a,[1,0,0])
        np.testing.assert_array_equal(b[0],[0,1,1])
        for g in ('ham','dojo'):
            for case,s in cases(g):
                z = np.load(DEFAULT/'runs'/f'{case}-{s}'/'selection.npz')
                for k in (2,4):
                    for kind in ('shared','individual'):
                        self.assertTrue(np.all(z[kind+str(k)]@z['cost']==k))


if __name__=='__main__':
    unittest.main()
