"""Reproduce tail alignment, out-of-sample preprocessing and archived benchmark scores."""
import csv
import hashlib
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bench_fit import (DEFAULT, DATA, SEEDS, DeepOKHS, observed, transform, forecast,
                       invert, laser, KNOWN, BLOCK)
from bench_score import (smape, nmse, choose_laser, controls, read, references, trained)


def table(name):
    with (DEFAULT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class BenchmarkTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(smape(np.array([0.,1.]),np.array([0.,-1.])),100)
        self.assertAlmostEqual(smape(np.array([2.]),np.array([1.])),200/3)
        y = np.array([[1.],[3.]])
        self.assertEqual(nmse(y,y*0+2),1)
        self.assertEqual(nmse(y,y*0),5)
        with self.assertRaises(ValueError):
            nmse(y,y[:,0])
        with self.assertRaises(ValueError):
            smape(y,y*np.nan)

    def test_sources_and_reference_predictions(self):
        root = DEFAULT/'input'
        for line in (root/'SHA256SUMS').read_text().splitlines():
            digest,path = line.split()
            self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
        data = read(root/DATA)
        for case,d in data.items():
            np.testing.assert_array_equal(observed(DEFAULT,case),d['values'][:1000])
        truth = {c:np.array(d['values'][1000:]) for c,d in data.items()}
        refs,checks = references(root,truth)
        self.assertEqual(len(checks),1993)
        self.assertEqual(sum('Neural ODE' in r for r in refs.values()),131)
        self.assertAlmostEqual(smape(truth['Lorenz'],refs['Lorenz']['RNNModel']),70.90431172265235)

    def test_history_only(self):
        x = observed(DEFAULT,'MacArthur')
        a,b,last,mu,sd,v = transform(x,'MacArthur')
        self.assertEqual(v.shape,(10,5))
        self.assertEqual(a.shape,(32,KNOWN+BLOCK,5))
        self.assertEqual(b.shape,(12,KNOWN+BLOCK,5))
        changed = x.copy()
        changed[800:] += 100
        a2,_,_,mu2,sd2,v2 = transform(changed,'MacArthur')
        for src,dst in zip((a,mu,sd,v),(a2,mu2,sd2,v2)):
            np.testing.assert_array_equal(src,dst)
        np.testing.assert_allclose(invert(last[0],'MacArthur',mu,sd,v),x[-KNOWN:],atol=1e-7)
        with self.assertRaises(ValueError):
            transform(np.vstack([x,x[:1]]),'MacArthur')

    def test_laser_lags_and_selection(self):
        x = observed(DEFAULT,'SantaFe6')
        y = laser(DEFAULT/'input'/'SantaFe.A.cont.rda',100)
        np.testing.assert_array_equal(y[:3,0],[72,178,122])
        _,b,last,mu,sd,v = transform(x,'SantaFe6')
        np.testing.assert_allclose(last[0,-1]*sd+mu,x[-6:,0][::-1])
        np.testing.assert_allclose(b[0,0]*sd+mu,x[800:806,0][::-1])
        scores = {'SantaFe1':{41:{'val_joint':2,'joint':y}},
                  'SantaFe6':{41:{'val_joint':1,'joint':y*0}}}
        self.assertEqual(choose_laser(scores)[0],'SantaFe6')
        for sub in scores.values():
            del sub[41]['joint']
        self.assertEqual(choose_laser(scores)[0],'SantaFe6')

    def test_saved_forecasts(self):
        for c in ('Lorenz','MacArthur','SantaFe6'):
            _,_,last,mu,sd,v = transform(observed(DEFAULT,c),c)
            d = trained(DEFAULT,c)[41]
            for name,stage in [('model','joint'),('original','original'),('calibrated','calibrated')]:
                m = DeepOKHS.load(DEFAULT/'runs'/c/'41'/'fit'/(name+'.pt'))
                pred = forecast(m,last,len(d[stage]))
                np.testing.assert_allclose(invert(pred[0],c,mu,sd,v),d[stage],rtol=1e-7,atol=1e-8)
            np.testing.assert_allclose(d['joint'][:BLOCK],d['recursive'][:BLOCK])

    def test_controls_and_forecast_failures(self):
        x = observed(DEFAULT,'SantaFe1')
        controls_out,_ = controls(x,100)
        with np.load(DEFAULT/'controls'/'SantaFe.npz') as f:
            for method,p in controls_out.items():
                np.testing.assert_allclose(f[method],p)
        failures = [v for v in table('seeds') if v['finite']=='False']
        self.assertEqual(len(failures),17)
        self.assertTrue(all(v['model']=='recursive' and float(v['smape'])==200 for v in failures))

    def test_recompute_main_result(self):
        scores = {}
        for case,series in read(DEFAULT/'input'/DATA).items():
            y = np.array(series['values'][1000:])
            r = trained(DEFAULT,case)
            self.assertEqual(set(r),set(SEEDS))
            scores[case] = np.median([smape(y,d['joint']) for d in r.values()])
        self.assertEqual(len(scores),133)
        self.assertAlmostEqual(np.median(list(scores.values())),109.86230157219322)
        for row in table('dysts'):
            if row['model']=='joint':
                self.assertAlmostEqual(float(row['h200']),scores[row['case']])
        for row in table('summary'):
            if row['model']=='joint' and row['horizon']=='200':
                self.assertEqual(int(row['n']),{'all':133,'no_pca':126,'common':131}[row['group']])
