"""Independent closure diagnostics on the held-out starts, after model selection."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.linalg import subspace_angles
from calibrate import ROOT,CASES,Q
from dynamics import trajectories
from joint_okhs import TrainingBatch
from joint_trial import JOBS,inputs
from limited_okhs import load_model


def whitened_error(z,r):
    # Normalize using the empirical second moment of the observables.
    _,s,vt = np.linalg.svd(z,full_matrices=False)
    if s[-1] <= s[0]*1e-10:
        raise ValueError('Numerically dependent observables')
    return float(np.linalg.norm((r @ vt.T)/s)**2/z.shape[1])


@torch.no_grad()
def check(job):
    case,seed,root = job
    folder = root/case/str(seed)
    torch.set_num_threads(1)
    _,_,t = inputs(case,seed)
    with np.load(folder/'new.npz') as f:
        x = trajectories(case,f['x0'],t,Q,4)
    models = {name:load_model(case,seed,folder/path) for name,path in
              [('start2','start2.pt'),('dynamics2','dynamics2/weights.pt'),
               ('space2','space2/weights.pt'),('joint2','joint2/weights.pt')]}
    values = {name:[] for name in models}
    for part in np.array_split(x,8):
        b = TrainingBatch(part,t,CASES[case][1],models['start2'])
        for name,m in models.items():
            z = m.encode(b.target,b.fixed_target)
            integral = torch.einsum('beqk,eq->bek',m.encode(b.nodes,b.fixed_nodes),b.weights)
            residual = z-m.encode(b.x[:,:1])-integral@m.matrix
            values[name].append((z.reshape(-1,2).numpy(),residual.reshape(-1,2).numpy()))
    rows = []
    reference = np.concatenate([u for u,r in values['start2']])
    for key,parts in values.items():
        z,r = (np.concatenate(items) for items in zip(*parts))
        rows.append(dict(case=case,seed=seed,method=key,whitened_defect=whitened_error(z,r),
                         angle_degrees=np.rad2deg(subspace_angles(reference,z)).max()))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'limited')
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool, (args.root/'closure.csv').open('w') as output:
        for i,rows in enumerate(pool.map(check,[(c,s,args.root) for c,s in JOBS])):
            if i==0:
                writer = csv.DictWriter(output,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            print(f'{i+1}/{len(JOBS)}',flush=True)
