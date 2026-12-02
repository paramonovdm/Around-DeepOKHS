"""Ablate the fitted generator with the original encoder, readout and regularization."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from calibrate import CASES, SEEDS, Q, ROOT, prepare, predict, mse
from operators import quadrature


def run(root):
    with (root/'generator_ablation.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['case','seed','variant','train_integral_mse','validation_mse'])
        for case in CASES:
            for seed in SEEDS:
                d = prepare(case,seed)
                x,t,model = d['x'],d['t'],d['model']
                ends = np.linspace(1,len(t)-1,16).round().astype(int)
                nodes,w = quadrature(x,t,t[ends],Q,12,'cpu')
                h = torch.einsum('beqk,eq->bek',model.encoder(nodes),w).numpy().reshape(-1,6)
                z = model.encoder(torch.as_tensor(x)).numpy()
                target = (z[:,ends]-z[:,:1]).reshape(-1,6)
                for name,mat in [('original',d['original']['matrix']),
                                 ('replace_W',np.linalg.lstsq(h,target,rcond=1e-7)[0])]:
                    spec = dict(d['original'],matrix=mat)
                    try:
                        with np.errstate(over='ignore',invalid='ignore'):
                            score = mse(predict(spec,model,d['val'],t,d['p']),d['val'],d['p'])
                    except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                        score = float('inf')
                    writer.writerow([case,seed,name,np.mean((h@mat-target)**2),score])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'calibration')
    torch.set_num_threads(1)
    with torch.no_grad():
        run(parser.parse_args().root)
