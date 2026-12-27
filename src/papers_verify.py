"""Re-evaluate published NFDE (without time) weights, saved at epoch 200."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from bench_score import write
from papers_dk import DEFAULT
from papers_nf import SEEDS, TASKS, data
from papers_fdeint import FDEint


@torch.no_grad()
def evaluate(root,task,seed):
    dataset = 'Reconstruction' if task=='Reconstruction' else 'Extrapolation'
    path = root/'input'/'nfde_weights'/dataset/str(seed)
    cfg = json.loads((path/'config.json').read_text())['model']
    w = torch.load(path/'model.pth',weights_only=True,map_location='cpu')
    assert not cfg['include_time'] and cfg['homogeneous']
    act = {'relu':F.relu,'leaky_relu':F.leaky_relu,'none':lambda v:v}[cfg['activation_FDE']]
    def rhs(time,z):
        for i in range(cfg['n_layers_hidden_FDE']+1):
            key = f'FDE.layers.{i}'
            z = F.linear(z,w[key+'.weight'],w[key+'.bias'])
            if i<cfg['n_layers_hidden_FDE']:
                z = act(z)
        return z
    y = torch.tensor(data(root,task,'test'),dtype=torch.float32)
    t = np.loadtxt(root/'input'/'filter'/'test'/'sample_0.csv.gz',skiprows=1,delimiter=',')[:y.shape[1],0]
    time = torch.tensor(t,dtype=torch.float32)[None,:,None].repeat(len(y),1,1)
    pred = FDEint(rhs,time,y[:,0],torch.tensor([cfg['alpha']]),h=time.diff(dim=1).min())
    log = root/'input'/'logs'/f'FDELowPassFilter{dataset}_without_time'/f'FDE_{seed}.csv'
    with log.open() as f:
        last = list(csv.DictReader(f))[-1]
    assert int(last[''])==199
    reported = float(last['test']) if task!='Independent' else None
    mse = F.mse_loss(pred,y).item()
    return dict(task=task,seed=seed,alpha=cfg['alpha'],epoch200=reported,measured=mse,
                relative_difference=abs(mse/reported-1) if reported else None),pred.numpy()


def verify(root):
    torch.set_num_threads(1)
    rows,preds = [],{}
    for task in TASKS:
        for seed in SEEDS:
            row,p = evaluate(root,task,seed)
            rows.append(row)
            preds[f'{task}_{seed}'] = p
    write(root/'authors_check.csv',rows)
    np.savez_compressed(root/'authors_nf.npz',**preds)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    verify(p.parse_args().root)
