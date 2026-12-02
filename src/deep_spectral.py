"""Learn rank-two fractional eigen-observables from nonlinearly mixed trajectories."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch import nn
from scipy.linalg import subspace_angles
from scipy.special import roots_jacobi, gamma
from spectral_trial import response, ROOT

EIG = np.array([-.15,-.4,-1.5,-3.])
Q = .8
SEEDS = range(12001,12013)
STEPS = 600


def observe(u,rotation):
    x = u.copy()
    x[...,0] += 1.2*u[...,2]**3
    x[...,1] -= 1.2*u[...,3]**3
    return x@rotation


def generate(seed):
    rng = np.random.default_rng(seed)
    rotation = np.linalg.qr(rng.normal(size=(4,4)))[0]
    initial = rng.uniform(-1.5,1.5,(432,4))
    train,val,test = np.split(initial,[128,176])
    ends = np.linspace(.125,2,12)
    nodes,w = roots_jacobi(8,Q-1,0)
    tt = (nodes+1)*ends[:,None]/2
    weights = w*(ends[:,None]/2)**Q/gamma(Q)
    time = np.linspace(0,8,81)
    def samples(init,t):
        return observe(init[:,None]*response(t,EIG,Q),rotation)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32)
    # Exact simulator observations at quadrature nodes, no numerical derivatives.
    train_nodes = samples(train,tt.ravel()).reshape(len(train),len(ends),len(nodes),4)
    return dict(rot=rotation,time=time,train=train,val=val,test=test,
                x0=tensor(observe(train,rotation)),xe=tensor(samples(train,ends)),
                xn=tensor(train_nodes),w=tensor(weights),xval=samples(val,time),
                xtest=samples(test,time),ends=ends)


class Encoder(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        self.skip = nn.Linear(4,2,bias=False)
        self.hidden = None
        if nonlinear:
            self.hidden = nn.Sequential(nn.Linear(4,32,bias=False),nn.Tanh(),
                                        nn.Linear(32,32,bias=False),nn.Tanh(),
                                        nn.Linear(32,2,bias=False))
        self.rate_param = nn.Parameter(torch.tensor([.0,.4]))

    def rates(self):
        return nn.functional.softplus(self.rate_param)

    def forward(self,x):
        z = self.skip(x)
        return z if self.hidden is None else z+self.hidden(x)


@torch.no_grad()
def readout(model,d):
    # Identical least-squares reconstruction, fitted on training observations only.
    x = torch.cat([d['x0'][:,None],d['xe']],dim=1).reshape(-1,4)
    return np.linalg.lstsq(model(x).double().numpy(),x.double().numpy(),rcond=1e-8)[0]


def propagation(z,rate,c,t):
    return (z[:,None]*response(t,-np.asarray(rate),Q))@c


@torch.no_grad()
def assess(model,d,split):
    x,t = d['x'+split],d['time']
    z = model(torch.tensor(x[:,0],dtype=torch.float32)).double().numpy()
    rates = model.rates().double().numpy()
    c = readout(model,d)
    pred = propagation(z,rates,c,t)
    return metrics(z,rates,pred,x,d[split],d),pred


def metrics(z,rates,pred,x,latent,d):
    error = pred-x
    far = d['time']>=4
    close = (d['time']>0)&(d['time']<=1)
    return dict(late=np.mean(error[:,far]**2),early=np.mean(error[:,close]**2),
                fast=np.mean((error[:,far]@d['rot'].T)[...,2:]**2),
                angle=np.rad2deg(subspace_angles(z,latent[:,:2])).max(),
                rate1=min(rates),rate2=max(rates),
                eig_error=max(abs(np.sort(rates)+EIG[:2])))


def train_model(d,seed,nonlinear,beta,out):
    torch.manual_seed(seed)
    model = Encoder(nonlinear)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    rng = np.random.default_rng(seed+10000)
    label = ('mlp' if nonlinear else 'linear') + ('-slow' if beta else '-closure')
    folder = out/f'seed-{seed}'/label
    folder.mkdir(parents=True)
    best = np.inf
    history = []
    for step in range(1,STEPS+1):
        ids = rng.choice(len(d['train']),24,replace=False)
        x0,xe = d['x0'][ids],d['xe'][ids]
        raw = model(x0)
        scale = raw.square().mean(0).add(1e-8).sqrt()
        z0,ze = raw/scale,model(xe)/scale
        integral = torch.einsum('beqd,eq->bed',model(d['xn'][ids])/scale,d['w'])
        residual = ze-z0[:,None]+integral*model.rates()
        z = torch.cat([z0[:,None],ze],1).reshape(-1,2)
        target = torch.cat([x0[:,None],xe],1).reshape(-1,4)
        with torch.no_grad():
            c = torch.linalg.lstsq(z,target).solution
        closure = residual.square().mean()
        reconstruction = (z@c-target).square().mean()
        loss = closure+.1*reconstruction+(z0.prod(-1).mean())**2+beta*model.rates().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%50==0:
            # Model selection uses only physical-coordinate validation forecasts.
            with torch.no_grad():
                x,t = d['xval'],d['time']
                z_initial = model(torch.tensor(x[:,0],dtype=torch.float32)).numpy()
                pred = propagation(z_initial,model.rates().numpy(),readout(model,d),t)
                score = np.mean((pred[:,t>=4]-x[:,t>=4])**2)
            history.append([step,closure.item(),reconstruction.item(),score])
            if score<best:
                epoch,best = step,score
                torch.save(model.state_dict(),folder/'best.pt')
            np.savetxt(folder/'history.csv',history,delimiter=',',
                       header='step,batch_closure,batch_reconstruction,validation_mse',comments='')
    model.load_state_dict(torch.load(folder/'best.pt',weights_only=True))
    scores,pred = assess(model,d,'test')
    np.savez_compressed(folder/'forecasts.npz',prediction=pred,readout=readout(model,d))
    return dict(seed=seed,method=label,step=epoch,validation=best,**scores)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    start = monotonic()
    with (out/'scores.csv').open('w',buffering=1) as f:
        writer = None
        for index,seed in enumerate(SEEDS):
            d = generate(seed)
            base = out/f'seed-{seed}'
            base.mkdir()
            np.savez_compressed(base/'test.npz',time=d['time'],truth=d['xtest'],
                                hidden_initial=d['test'],rotation=d['rot'])
            for j,(nl,beta) in enumerate([(False,0.),(False,.1),(True,0.),(True,.1)]):
                row = train_model(d,seed,nl,beta,out)
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                n = index*4+j+1
                elapsed = monotonic()-start
                line = f'{n}/48 {seed} {row["method"]} elapsed={elapsed:.1f}s ETA={elapsed*(48/n-1):.1f}s'
                print(line,flush=True)
                with (out/'progress.log').open('a') as log:
                    log.write(line+'\n')
            train_t = np.r_[0,d['ends']]
            hidden = d['train'][:,None]*response(train_t,EIG,Q)
            c = np.linalg.lstsq(hidden[...,:2].reshape(-1,2),
                                observe(hidden,d['rot']).reshape(-1,4),rcond=None)[0]
            def oracle(split):
                z = d[split][:,:2]
                pred = propagation(z,-EIG[:2],c,d['time'])
                return metrics(z,-EIG[:2],pred,d['x'+split],d[split],d)
            writer.writerow(dict(seed=seed,method='true-slow',step=0,
                                 validation=oracle('val')['late'],**oracle('test')))
            # Upper limit on linear decoding at t=0, evaluated on fresh states.
            lin = np.linalg.lstsq(d['x0'].numpy(),d['train'][:,:2],rcond=None)[0]
            rel = np.mean((d['xtest'][:,0]@lin-d['test'][:,:2])**2)/np.mean(d['test'][:,:2]**2)
            (base/'linear-approximation.json').write_text(json.dumps(dict(relative_test_mse=rel)))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results'/'deep-spectral')
    torch.set_num_threads(1)
    run(p.parse_args().output)
