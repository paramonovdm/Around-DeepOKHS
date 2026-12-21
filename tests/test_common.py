"""Common-pair regression tests, including the published out-of-sample predictions."""
import csv
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common_base import DEFAULT,JOBS
from common_okhs import best_pair,contains,load_bank,normalized_loss,predict_common
from common_score import LABELS,SPLITS
from common_trial import NEW,CONTROLS,archived
from limited_diagnostics import whitened_error


class TestCommon(unittest.TestCase):
    def test_risk_not_frequency(self):
        pairs = torch.tensor([[0,1],[2,3],[4,5]])
        sets = torch.tensor([[0,1,2,3],[0,1,4,5],[2,3,4,5]])
        proxy = torch.tensor([[0.,1.,0.],[1.,0.,1.],[2.,2.,2.]])
        true = torch.tensor([[9.,9.,9.],[1.,1.,1.],[2.,2.,2.]])
        core,kept,risk = best_pair(pairs,sets,proxy,true)
        self.assertEqual(core.tolist(),[4,5])
        self.assertEqual(kept.tolist(),[1,2])
        np.testing.assert_allclose(risk,[19/3,9,1])
        with self.assertRaises(ValueError):
            best_pair(torch.tensor([[0,5],[0,9]]),sets,proxy,true)

    def test_normalization_and_gradients(self):
        g = torch.Generator().manual_seed(170)
        z,r = [torch.randn(5,7,6,generator=g,dtype=torch.double) for _ in range(2)]
        q = torch.linalg.qr(torch.randn(3,6,4,generator=g,dtype=torch.double))[0]
        ids = torch.tensor([0,2,2,0,2])
        expected = np.mean([whitened_error((z@q[i]).flatten(0,1).numpy(),
                                           (r@q[i]).flatten(0,1).numpy()) for i in ids])
        self.assertAlmostEqual(normalized_loss(z,r,q,ids).item(),expected,places=7)
        for v in (z,r,q):
            v.requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(lambda a,b,c:normalized_loss(a,b,c,ids),
                                                  (z,r,q),fast_mode=True))

    @torch.no_grad()
    def test_all_mandatory_planes_are_invariant_and_unsplit(self):
        for c,s in JOBS:
            m,obj = load_bank(DEFAULT/c/str(s)/'common'/'weights.pt')
            core = obj['core']
            self.assertTrue(contains(core[None],m.ids).all())
            self.assertTrue(torch.equal(core,obj['pairs'][obj['risks'].argmin()]))
            p,d,w = m.matrices()
            for ids in [core,*m.ids]:
                self.assertEqual(len(ids.unique()),len(ids))
                self.assertTrue(all(int(row[ids].sum()) in (0,int(row.sum())) for row in m.incidence))
                torch.testing.assert_close(w@p[:,ids],p[:,ids]@d[ids][:,ids],atol=1e-7,rtol=1e-7)

    def test_forecast_from_prefix(self):
        for c,s in JOBS:
            path = DEFAULT/c/str(s)
            with np.load(path/'examples.npz') as ex, np.load(path/'new.npz') as raw:
                y,core,extra = predict_common(path/'common'/'weights.pt',ex['truth'][:,:int(ex['n'])])
                np.testing.assert_allclose(y,ex['common'],atol=1e-10,rtol=1e-8)
                np.testing.assert_array_equal(core,raw['core'])
                ids = np.column_stack([np.tile(core,(len(y),1)),extra])
                chosen = raw['candidates'][raw['ids_common'][:len(y)]]
                np.testing.assert_array_equal(np.sort(ids),np.sort(chosen))

    def test_reject_bad_inputs(self):
        path = DEFAULT/'logistic'/'83'
        with np.load(path/'examples.npz') as ex:
            x = ex['truth'][:,:int(ex['n'])].copy()
            for bad in (x[:0],x[:,:-1],ex['truth'],x[0],x*np.nan):
                with self.assertRaises(ValueError):
                    predict_common(path/'common'/'weights.pt',bad)
            with self.assertRaises(ValueError):
                predict_common(path/'free'/'weights.pt',x)

    def test_validation_checkpoints(self):
        count = 0
        for c,s in JOBS:
            for name in NEW+(() if archived(c,s) else CONTROLS):
                path = DEFAULT/c/str(s)/name
                fit = json.loads((path/'fit.json').read_text())
                with (path/'history.csv').open() as f:
                    best = min(csv.DictReader(f),key=lambda row:float(row['validation_mse']))
                self.assertEqual(fit['iteration'],int(best['iteration']))
                self.assertEqual(fit['validation'],float(best['validation_mse']))
                self.assertTrue((path/'weights.pt').is_file())
                count += 1
        self.assertEqual(count,246)

    def test_paired_scores(self):
        with (DEFAULT/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        vals = {(r['case'],int(r['seed']),r['split'],r['method']):float(r['mse']) for r in rows}
        self.assertEqual(len(rows),len(vals))
        self.assertEqual(len(vals),len(JOBS)*len(SPLITS)*len(LABELS))
        starts = {}
        for c,s in JOBS:
            for split in SPLITS:
                with np.load(DEFAULT/c/str(s)/(split+'.npz')) as raw:
                    np.testing.assert_array_equal(starts.setdefault((c,split),raw['x0']),raw['x0'])
                    for key in LABELS:
                        losses = raw[key]
                        self.assertEqual(losses.shape,(512,))
                        self.assertTrue(np.isfinite(losses).all())
                        self.assertEqual(losses.mean(),vals[c,s,split,key])
                    all_loss = raw['per_candidate']
                    np.testing.assert_array_equal(raw['oracle'],all_loss.min(0))
                    self.assertEqual(len(np.unique(raw['ids_fixed'])),1)
                    for key in ('fixed','common'):
                        np.testing.assert_array_equal(raw[key],all_loss[raw['ids_'+key],np.arange(512)])
