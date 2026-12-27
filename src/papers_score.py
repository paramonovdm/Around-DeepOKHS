"""Using only x(0), reproduce the DeepKoopman notebook prediction metric."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from bench_score import write
from papers_dk import CASES, DEFAULT, read_split, grid
from deep_okhs import DeepOKHS
from operators import forecast
from run import Model


def dk_score(root):
    torch.set_num_threads(1)
    rows,curves = [],[]
    for name,(_,n,dt,dim,count,lam,loss) in CASES.items():
        folder = root/'dk'/name
        y = read_split(root,name,'test')
        t = grid(name)
        prefix = y[:,:1].copy()
        model = DeepOKHS.load(folder/'model.pt')
        pred = model.predict(prefix)
        cal = DeepOKHS.load(folder/'calibrated.pt').predict(prefix)
        net = Model(dim,6,24).double()
        net.load_state_dict(torch.load(folder/'encoder'/'best.pt',map_location='cpu',weights_only=True))
        with torch.no_grad(), np.load(folder/'pretrained.npz') as f:
            init = net.encoder(torch.from_numpy(prefix[:,0])).numpy()
            raw = forecast(net.W.T.numpy(),f['readout'],init,prefix,t,t==0,1.)[:,1:]
        def errors(p):
            if p.shape!=y[:,1:].shape or not np.isfinite(p).all():
                raise ValueError(name)
            return ((y[:,1:]-p)**2).mean(axis=(0,2))
        full,before,original = map(errors,(pred,cal,raw))
        for j in range(len(full)):
            curves.append(dict(case=name,step=j+1,t=t[j+1],deep=full[j],calibrated=before[j],original=original[j]))
        ref = loss/lam
        score = full[:30].mean()
        with np.load(folder/'dictionary.npz') as spec:
            label = str(spec['label'])
        iteration = json.loads((folder/'joint'/'fit.json').read_text())['iteration']
        rows.append(dict(case=name,test=count,horizon=30,dt=dt,dictionary=label,joint_step=iteration,
                         prediction_loss=loss,recon_lam=lam,author_mse=ref,original=original[:30].mean(),
                         calibrated=before[:30].mean(),deep=score,author_over_deep=ref/score,
                         all_steps=n-1,full_horizon_mse=full.mean()))
        np.savez_compressed(folder/'test.npz',truth=y,prediction=pred,calibrated=cal,original=raw,time=t)
        print(name,'Deep',score,'reference',ref,'reference/ours',ref/score,flush=True)
    write(root/'koopman.csv',rows)
    write(root/'horizons.csv',curves)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    dk_score(p.parse_args().root)
