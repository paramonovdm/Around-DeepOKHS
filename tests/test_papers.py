"""Published splits, DeepKoopman metric, batch-equivalence and NFDE cross-checks."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import calibrate
from deep_okhs import DeepOKHS
from joint_okhs import TrainingBatch
from papers_dk import DEFAULT, CASES, grid, read_split
from papers_joint import Chunk, reduce_losses
from papers_nf import PARTS, SEEDS, TASKS, data, l1, reference, author_order
from papers_stream import statistics,search
from papers_verify import evaluate
from operators import quadrature


def rows(file):
    with (DEFAULT/file).open() as f:
        return list(csv.DictReader(f))


class PaperTests(unittest.TestCase):
    def test_input_digests(self):
        base = DEFAULT/'input'
        for line in (base/'SHA256SUMS').read_text().splitlines():
            digest,path = line.split(maxsplit=1)
            self.assertEqual(hashlib.sha256((base/path).read_bytes()).hexdigest(),digest)

    def test_deepkoopman_forecasts(self):
        table = {r['case']:r for r in rows('koopman.csv')}
        self.assertEqual(set(table),set(CASES))
        for name,(_,n,dt,dim,count,weight,loss) in CASES.items():
            folder = DEFAULT/'dk'/name
            row = table[name]
            x = read_split(DEFAULT,name,'test')
            self.assertEqual(x.shape,(count,n,dim))
            m = DeepOKHS.load(folder/'model.pt')
            self.assertEqual(m.known,1)
            p = m.predict(x[:,:1],time=grid(name))
            with np.load(folder/'test.npz') as f:
                np.testing.assert_allclose(p,f['prediction'],rtol=1e-7,atol=1e-11)
            a = np.mean([np.mean((p[:,i]-x[:,i+1])**2) for i in range(30)])
            self.assertAlmostEqual(float(row['prediction_loss'])/weight,loss/weight,places=15)
            np.testing.assert_allclose(a,float(row['deep']),rtol=.05 if a<1e-21 else 1e-7,atol=1e-27)
            self.assertAlmostEqual(float(row['deep'])*float(row['author_over_deep'])/float(row['author_mse']),1.)

    def test_streamed_calibration(self):
        t = grid('Pendulum')
        folder = DEFAULT/'dk'/'Pendulum'
        net = DeepOKHS.load(folder/'calibrated.pt').model.net
        with np.load(folder/'test.npz') as f:
            x = f['truth'][:43]
        ends = np.unique(np.linspace(1,len(t)-1,32).round().astype(int))
        nodes,w = quadrature(x,t,t[ends],1.,20,'cpu')
        d = dict(x=x,t=t,model=net,val=x[-6:],p=t==0,q=1.,score=np.inf,
                 ends=ends,nodes=nodes.numpy(),w=w.numpy())
        stats = statistics(x,t,net,block=11,verbose=False)
        with torch.no_grad():
            for degree in (0,2,5):
                ref = dict(calibrate.search(d.copy(),degree))
                new = dict(search(d.copy(),stats,degree))
                self.assertEqual(set(new),set(ref))
                np.testing.assert_allclose(list(new.values()),list(ref.values()),rtol=3e-5,atol=2e-11)

    def test_streamed_gradients(self):
        folder = DEFAULT/'dk'/'FluidFlowBox'
        model = DeepOKHS.load(folder/'calibrated.pt').model
        t = grid('FluidFlowBox')
        with np.load(folder/'test.npz') as f:
            x = f['truth'][:11]
        w = torch.tensor([1.,.05,.05],dtype=torch.double)
        for key,p in model.named_parameters():
            p.requires_grad_(not key.startswith('net.'))
        ref = TrainingBatch(x,t,0.,model).losses(model,'joint')
        (ref@w).backward()
        grad = [p.grad.clone() for p in model.parameters() if p.requires_grad]
        model.zero_grad()
        got = reduce_losses([Chunk(model,x[:7],t),Chunk(model,x[7:],t)],model,w)
        torch.testing.assert_close(got,ref,rtol=1e-7,atol=1e-12)
        for a,b in zip(grad,[p.grad for p in model.parameters() if p.requires_grad]):
            torch.testing.assert_close(a,b,rtol=2e-6,atol=2e-9)

    def test_l1_and_seeds(self):
        for i,part in enumerate(PARTS):
            x = data(DEFAULT,'Reconstruction',part)
            self.assertEqual(x.shape,(25,200,1))
            np.testing.assert_allclose(x,l1(200,42+i,1+.5*i),atol=2e-7,rtol=0)
        train = data(DEFAULT,'Extrapolation','train')
        test = data(DEFAULT,'Extrapolation','test')
        np.testing.assert_allclose(test[:,:15],train)
        self.assertFalse(np.allclose(test[:,0],data(DEFAULT,'Independent','test')[:,0]))

    def test_nf_scores(self):
        for folder,file in [('nf','filter'),('ordinary','ordinary'),('matched','matched')]:
            table = {r['task']:r for r in rows(file+'.csv') if r['model']=='Deep OKHS'}
            for task in TASKS:
                scores = []
                for seed in SEEDS:
                    path = DEFAULT/folder/task/str(seed)
                    m = DeepOKHS.load(path/'fit'/'model.pt')
                    expected = {'nf':.8,'ordinary':1.,'matched':author_order(DEFAULT,task,seed)}[folder]
                    self.assertEqual(m.model.q,expected)
                    with np.load(path/'output.npz') as r:
                        y,p = r['truth'],r['prediction']
                        np.testing.assert_allclose(p[:,0],y[:,0])
                        np.testing.assert_allclose(m.predict(y[:,:1],time=r['time']),p[:,1:],atol=1e-9)
                        scores.append(np.mean((y-p)**2))
                self.assertAlmostEqual(float(table[task]['mean']),np.mean(scores),places=12)

    def test_reference_weights_and_epoch(self):
        for task in TASKS[:2]:
            published = reference(DEFAULT,task,'FDE','without')
            self.assertEqual(len(published),4)
            for seed in SEEDS:
                r,_ = evaluate(DEFAULT,task,seed)
                self.assertLess(r['relative_difference'],3e-5)
        self.assertAlmostEqual(reference(DEFAULT,'Extrapolation','FDE','without').mean(),3.54656099e-5,places=12)
