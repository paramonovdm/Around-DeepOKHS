"""Independent ETTh endpoint check via SciPy and augmented least squares."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import expm
import torch
from extra_fit import (DEFAULT, SEEDS, ETT, VALID, END, LOOKBACK, STEP, DeepOKHS, ett_data)
from bench_score import write


def check(root):
    torch.set_num_threads(1)
    rows = []
    for name in ETT:
        x = ett_data(root/'input'/(name+'.csv'))
        for seed in SEEDS:
            path = root/'runs'/name/str(seed)
            m = DeepOKHS.load(path/'fit'/'model.pt')
            net = m.model
            with np.load(path/'output.npz') as d:
                b = d['basis']
                z = (x-d['mu'])/d['sd']
            a,c = net.matrix.detach().numpy(),net.readout.detach().numpy()
            alpha = np.linalg.eigvals(a).real.max()
            grid = np.arange(LOOKBACK+720)*STEP
            starts = np.array([VALID, VALID+1080, END-720])
            obs = z[starts[:,None]+np.arange(-LOOKBACK,0)]@b
            p = m.predict(obs,time=grid)@b.T
            with torch.no_grad():
                prior = net.encode(torch.from_numpy(obs[:,0])).numpy()@net.initial_map.detach().numpy()
            # Use a separately evaluated exponential and solve the rectangular system directly.
            design = np.vstack([(expm(t*a)@c).T for t in grid[:LOOKBACK]])
            penalty = np.sqrt(net.anchor)*max(1.,np.linalg.norm(design,2))
            mat = np.vstack((design,penalty*np.eye(len(a))))
            rhs = np.vstack((obs.reshape(len(obs),-1).T,penalty*prior.T))
            coeff = np.linalg.lstsq(mat,rhs,rcond=None)[0].T
            checkpoints = [0,95,191,335,719]
            independent = np.stack([coeff@expm(grid[LOOKBACK+j]*a)@c@b.T for j in checkpoints],axis=1)
            np.testing.assert_allclose(p[:,checkpoints],independent,rtol=1e-6,atol=1e-7)
            with np.load(root/(name+'_errors.npz')) as d:
                losses = d[f'{seed}_720'][:,0]
                target = z[starts[:,None]+np.arange(720)]
                np.testing.assert_allclose(losses[starts-VALID],np.mean((p-target)**2,(1,2)),rtol=1e-8)
                daily = d['daily_720'][:,0]
            rows.append(dict(dataset=name,seed=seed,max_real_eigenvalue=alpha,
                             largest_growth_720=np.exp(alpha*STEP*720),max_abs_difference=np.max(abs(p[:,checkpoints]-independent)),
                             median_window_mse=np.median(losses),wins_vs_daily=int(sum(losses<daily)),windows=len(losses)))
    write(root/'ett_check.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    check(p.parse_args().root)
