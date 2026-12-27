"""Run the NeuroBench reference implementations on the same 30 offsets, tau 17."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from primary_fit import DEFAULT, mg_series, parallel


def reference(job):
    i,checkout,root = job
    sys.path.insert(0,str(checkout))
    from echo_state_network import EchoStateNetwork
    from lstm_model import LSTMModel
    torch.set_num_threads(1)
    torch.manual_seed(i)
    folder = root/'runs'/f'mg{i:02d}-{i}'
    z = torch.from_numpy(mg_series(root,i)[:751]).double()
    x,y = z[:750,None,None],z[1:,None]
    # Both reference nets ignore every input after the first in autonomous mode.
    start = torch.zeros_like(x)
    start[0] = z[-1]
    with (checkout/'model_data/echo_state_network_hyperparameters.csv').open() as f:
        cfg = next(r for r in csv.DictReader(f) if r['tau']=='17')
    with torch.no_grad():
        esn = EchoStateNetwork(1,int(cfg['reservoir_size']),
                  torch.tensor([float(cfg['scale_bias']),float(cfg['scale_input'])],dtype=torch.float64),
                  *[float(cfg[k]) for k in ('connect_prob','spectral_radius','leakage','ridge_param')],
                  seed_id=i)
        esn.fit(x,y[45:],45)
        np.save(folder/'ESN.npy',esn.eval()(start).flatten().numpy())
    torch.manual_seed(i)
    model = LSTMModel(input_dim=50,hidden_size=40,n_layers=1,output_dim=1,
                      mode='single_step',dtype=torch.float64,device=torch.device('cpu'))
    opt = torch.optim.Adam(model.parameters(),lr=.005,weight_decay=.001)
    with (folder/'LSTM.csv').open('w',buffering=1) as f:
        print('epoch,mse',file=f)
        for epoch in range(200):
            pred = model(x)
            assert pred.shape==y.shape
            loss = torch.nn.functional.mse_loss(pred,y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            print(epoch+1,loss.item(),sep=',',file=f)
    with torch.no_grad():
        model(x)
        model.mode = 'autonomous'
        np.save(folder/'LSTM.npy',model.eval()(start).flatten().numpy())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkout',type=Path)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=6)
    args = p.parse_args()
    parallel(reference,[(i,args.checkout,args.root) for i in range(30)],args.workers)
