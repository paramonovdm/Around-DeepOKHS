"""Cross-check archived paired experiments and independent implementations."""
import csv
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from noise_comparison import ROOT, METHODS, direct, transition_methods, baseline, summarize
from noise_fit import JOBS

OUT=Path(__file__).resolve().parents[1]/'results/noise-comparison'


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


class Comparison(unittest.TestCase):
    def test_no_future(self):
        rng=np.random.default_rng(97)
        a=rng.normal(size=(30,8,2))
        b=rng.normal(size=(12,8,2))
        for rbf in [True,False]:
            fun,_=direct(a,b,4,rbf)
            self.assertEqual(fun(a[:,:4]).shape,(30,4,2))
            with self.assertRaises(ValueError):
                fun(a)
        for method in ['DMD','EDMD']:
            last,hist=transition_methods(a,np.arange(8),4,method)
            np.testing.assert_allclose(last(b[:,:4]),baseline(a,b[:,3],4,method))
            with self.assertRaises(ValueError):
                hist(b)

    def test_linear_output(self):
        a=np.arange(1.,31.)[:,None,None]*np.linspace(1.,2.,8)[None,:,None]
        fun,_=direct(a[:20],a[20:25],3,False)
        np.testing.assert_allclose(fun(a[25:,:3]),a[25:,3:],rtol=1e-7)
        obs=a[25:,:3]
        for model in transition_methods(a,np.arange(8),3,'DMD'):
            np.testing.assert_allclose(model(obs+1)+model(obs-1),2*model(obs))

    def test_kernel_against_augmented_system(self):
        from scipy.spatial.distance import cdist,pdist
        rng=np.random.default_rng(321)
        a=rng.normal(size=(22,7,2))
        b=rng.normal(size=(6,7,2))
        pred,par=direct(a,b,4,True)
        mu,sd=a.mean((0,1)),a.std((0,1))
        x=((a[:,:4]-mu)/sd).reshape(22,-1)
        y=((a[:,4:]-mu)/sd).reshape(22,-1)
        u=((b[:,:4]-mu)/sd).reshape(6,-1)
        w=np.median(pdist(x))*par['width_factor']
        k=np.exp(-cdist(x,x,'sqeuclidean')/(2*w*w))
        cent=np.eye(22)-1/22
        lam=par['ridge']*max(1,np.linalg.norm(cent@k@cent,2))
        mat=np.block([[k+lam*np.eye(22),np.ones((22,1))],
                      [np.ones((1,22)),np.zeros((1,1))]])
        coef=np.linalg.solve(mat,np.vstack([y,np.zeros((1,6))]))
        p=np.exp(-cdist(u,x,'sqeuclidean')/(2*w*w))@coef[:-1]+coef[-1]
        np.testing.assert_allclose(pred(b[:,:4]),mu+sd*p.reshape(6,3,2),rtol=1e-7,atol=1e-8)

    def test_confirmation(self):
        rows=read(OUT/'confirmation.csv')
        self.assertEqual(len(rows),(21+27)*2*3)
        def key(r):
            return (r['case'],r['seed'],r['split'],r['h'],float(r['pct']))
        old={key(r):r for r in read(OUT/'external.csv') if r['method']=='joint'}
        for row in rows:
            self.assertTrue(np.isfinite(float(row['rmse'])))
            if row['split']=='fresh512':
                self.assertEqual(row['n'],'512')
            elif row['method']=='joint':
                for k in ('rmse','shift'):
                    np.testing.assert_allclose(float(row[k]),float(old[key(row)][k]),atol=1e-7)

    def test_failure(self):
        target=np.ones((2,4,1))
        row,part=summarize(target[None]*np.nan,target,target,np.ones(1))
        self.assertTrue(np.isinf(row['rmse']))
        self.assertIsNone(part)

    def test_inventory(self):
        for group,count in [('primary',21*10*12),('training',21*3*3*7),('external',3*12*3*4)]:
            rows=read(OUT/(group+'.csv'))
            self.assertEqual(len(rows),count)
            self.assertEqual(len({tuple(list(r.values())[:-5]) for r in rows}),count)
            failed=[r for r in rows if not np.isfinite(float(r['rmse']))]
            if group=='external':
                self.assertEqual(len(failed),9)
                self.assertTrue(all(r['method']=='SINDy' and r['case']=='double'
                                    and r['h']=='200' for r in failed))
            else:
                self.assertFalse(failed)

    def test_paired_reference(self):
        for group,file in [('primary','archive'),('training','history'),('external','external')]:
            def key(r):
                return (r['case'],r['seed'],r.get('kind'),r.get('h'),r.get('split'),
                        None if group=='primary' else r.get('train'),float(r['pct']))
            prev={key(r):r for r in read(ROOT/'results/noise'/(file+'.csv'))
                  if group!='external' or r['method']=='full'}
            for row in read(OUT/(group+'.csv')):
                if row['method']=='joint':
                    other=prev[key(row)]
                    for field in ('shift','rmse','p95_shift','native_mse'):
                        np.testing.assert_allclose(float(row[field]),float(other[field]),
                                                   rtol=1e-6,atol=1e-8,err_msg=str(key(row)))

    def test_saved_trajectory_metrics(self):
        rows=read(OUT/'primary.csv')
        self.assertEqual({r['method'] for r in rows},set(METHODS))
        for case,seed in JOBS:
            with np.load(OUT/'runs'/f'primary-{case}-{seed}.npz') as f:
                for r in rows:
                    if r['case']!=case or int(r['seed'])!=seed:
                        continue
                    data=f["{method}_{kind}_".format(**r)+format(float(r['pct']),'g')]
                    self.assertEqual(data.shape,(2,256))
                    np.testing.assert_allclose(100*np.sqrt(data.mean(axis=1)),
                        [float(r['shift']),float(r['rmse'])],atol=1e-10)


if __name__=='__main__':
    unittest.main()
