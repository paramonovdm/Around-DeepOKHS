import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run import ROOT
from dynamics import CASES
from joint_okhs import TrainingBatch, calibrated_model, flow
from joint_trial import inputs
from selected_okhs import (Selected, Reference, contributions, load_selected,
                           predict_selected)
from selected_trial import tasks, RULES


class Selection(unittest.TestCase):
    def test_leave_one_out(self):
        y = torch.randn(4,3,5,2,dtype=torch.float64)
        ref = torch.randn_like(y[0])
        full = y.sum(0)
        u = contributions(y,ref)
        for j in range(len(y)):
            expected = ((full-y[j]-ref).square()-(full-ref).square()).mean((-2,-1))
            torch.testing.assert_close(u[j],expected)

    def test_reference_excludes_own_target(self):
        x,_,_ = inputs('lotka',41)
        ref = Reference(x,10).crossfit()
        changed = x.copy()
        changed[0,10:] += 1.
        other = Reference(changed,10).crossfit()
        torch.testing.assert_close(ref[0],other[0])
        self.assertGreater(float((ref[1:]-other[1:]).abs().max()),1e-6)

    def test_reduced_evolution_and_real_blocks(self):
        for case,s,k in [('lotka',41,2),('logistic',67,4)]:
            m = Selected(calibrated_model(case,s),k)
            times = torch.linspace(0,2,8,dtype=torch.float64)
            with torch.no_grad():
                q,h,(_,_,w,_) = m.transfers(times)
                torch.testing.assert_close(w,m.base.matrix)
                for a,b in zip(q,h):
                    g = a.T@w@a
                    torch.testing.assert_close(w@a,a@g)
                    torch.testing.assert_close(flow(g,times),b)
                count = m.mask@m.incidence.sum(1)
                torch.testing.assert_close(count,torch.full_like(count,k))
                with self.assertRaises(ValueError):
                    Selected(m.base,len(w))

    def test_gradients_and_hard_choice(self):
        c,s = 'lotka',53
        x,v,t = inputs(c,s)
        m = Selected(calibrated_model(c,s),2)
        b = TrainingBatch(x[:5],t,CASES[c][1],m.base)
        m.initialize(torch.tensor(x),torch.tensor(v),b.times,b.n)
        ref = Reference(x,b.n).crossfit()[:5]
        paths,idx,_,_ = m.run(b.x[:,:b.n],b.times,'utility',ref)
        torch.testing.assert_close(idx,(paths[:,:,b.n:]-ref).square().mean((2,3)).argmin(0))
        loss = lambda: m.losses(b,'utility',ref)[0]
        loss().backward()
        for p in (m.rotation,m.shift,m.b,m.c,m.base.shifts[0]):
            norm = p.grad.norm()
            self.assertGreater(float(norm),0.)
            direction = p.grad/norm
            with torch.no_grad():
                start = p.clone()
                def evaluate(h):
                    p.copy_(start+h*direction)
                    return loss().item()
                h = 1e-6
                fd = (evaluate(h)-evaluate(-h))/(2*h)
                p.copy_(start)
                np.testing.assert_allclose(fd,norm.item(),rtol=2e-4,atol=1e-8)

    def test_saved_forecasts(self):
        root = ROOT/'results'/'selected'
        for case,seed,k in tasks():
            folder = root/case/str(seed)
            with np.load(folder/'examples.npz') as f:
                n = int(f['known'])
                obs = f['truth'][:,:n]
                for rule in RULES:
                    path = folder/str(k)/rule
                    h = np.genfromtxt(path/'history.csv',delimiter=',',names=True)
                    fit = json.loads((path/'fit.json').read_text())
                    best = h[h['validation_mse'].argmin()]
                    self.assertEqual(fit['iteration'],best['iteration'])
                    self.assertEqual(fit['validation'],best['validation_mse'])
                    weights = path/'weights.pt'
                    y,ids = predict_selected(weights,obs)
                    self.assertEqual(ids.shape,(len(obs),k))
                    if rule!='random':
                        np.testing.assert_allclose(y,f[f'{k}_{rule}'],rtol=1e-7,atol=1e-9)
                    if rule=='utility':
                        m,obj = load_selected(weights)
                        np.testing.assert_array_equal(ids,m.ids[f[f'{k}_choices'][:len(obs)]].numpy())
                        with self.assertRaises(ValueError):
                            predict_selected(weights,f['truth'])

    def test_common_pair(self):
        root = ROOT/'results'/'selected'
        with (root/'core.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),16)
        for r in rows:
            folder = root/r['case']/r['seed']
            pair = [int(i) for i in r['pair'].split()]
            path = folder/'4'/'utility'/'weights.pt'
            with np.load(folder/'examples.npz') as f:
                n = int(f['known'])
                obs = f['truth'][:,:n]
                y,ids = predict_selected(path,obs,required_pair=pair)
                self.assertTrue(np.isin(ids,pair).sum(1).min()==2)
                sets = f['4_ids'][f['4_choices']]
                match = np.isin(sets,pair).sum(1)==2
                self.assertEqual(int(match.sum()),int(r['new']))
                np.testing.assert_allclose(y[match[:6]],f['4_utility'][match[:6]],atol=1e-9)
                with self.assertRaises(ValueError):
                    predict_selected(path,obs,required_pair=[0,0])

    def test_paired_scores(self):
        root = ROOT/'results'/'selected'
        with (root/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),37*19*3)
        for r in rows:
            path = root/r['case']/r['seed']/r['k']/(r['split']+'.npz')
            with np.load(path) as f:
                e = f[r['method']]
                self.assertEqual(e.shape,(512,))
                np.testing.assert_allclose(e.mean(),float(r['mse']),atol=0)
                if r['method']=='utility':
                    self.assertTrue(np.all(e>=f['oracle_utility']))
                    self.assertTrue(np.all(f['global']>=f['oracle_utility']))
                    if r['split']=='new':
                        np.testing.assert_allclose(float(r['defect']),
                                                   f['defect_utility'][f['ids_utility']].mean())


if __name__=='__main__':
    unittest.main()
