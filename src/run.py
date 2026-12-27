"""Run all three examples; experiment files live under results/<run>/."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
from time import monotonic
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from dynamics import CASES, PAPER, trajectories
from operators import quadrature, gram, read, fixed_models, forecast

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("Kernel DMD", "OKHS", "Deep OKHS")


class ResidualMap(nn.Module):
    def __init__(self, inputs, outputs, width):
        super().__init__()
        self.skip = nn.Linear(inputs, outputs, bias=False)
        self.mlp = nn.Sequential(nn.Linear(inputs,width),nn.ELU(),
                                 nn.Linear(width,width),nn.ELU(),nn.Linear(width,outputs))
        nn.init.eye_(self.skip.weight)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return self.skip(x) + self.mlp(x)


class Model(nn.Module):
    def __init__(self, dim, latent, width):
        super().__init__()
        self.encoder = ResidualMap(dim,latent,width)
        self.decoder = ResidualMap(latent,dim,width)
        self.W = nn.Parameter(torch.diag(torch.linspace(-.1,-.6,latent)))


def json_file(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,path)


def save_plot(fig,path):
    tmp = path.with_suffix('.tmp.png')
    fig.tight_layout()
    fig.savefig(tmp,dpi=135)
    plt.close(fig)
    os.replace(tmp,path)


def plot_training(rows, out):
    a = np.array(rows)
    fig, ax = plt.subplots(1,2,figsize=(9,3.5))
    ax[0].semilogy(a[:,0],a[:,1],label="integral")
    ax[0].semilogy(a[:,0],a[:,2],label="reconstruction")
    ax[1].semilogy(a[:,0],a[:,3],color="tab:green",label="validation forecast")
    for axis in ax:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("MSE")
        axis.legend()
        axis.grid(alpha=.2)
    save_plot(fig,out/'learning.png')


def run_case(name, seed, a, root):
    out = root / name / f'seed-{seed}'
    out.mkdir(parents=True)
    start = monotonic()
    device = a.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    end, cut, low, high = CASES[name]
    dim = len(low)
    initial = rng.uniform(low,high,size=(a.train+a.val+a.test,dim))
    time = np.linspace(0,end,round(end/.05)+1)
    prefix = time <= cut+1e-12
    x = trajectories(name,initial,time,a.q,4)
    refined = trajectories(name,initial[:4],time,a.q,8)
    reference_delta = float(np.max(np.abs(x[:4]-refined)))
    train,val,test = np.split(x,[a.train,a.train+a.val])
    np.savez_compressed(out/'data.npz', time=time,train=train,validation=val,test=test)
    def tensor(x):
        return torch.as_tensor(x, device=device)
    choices = {}
    diagnostic = {}
    for scale in a.bandwidth_scales:
        okhs,dmd,info = fixed_models(train,val,time,prefix,a.q,a.order,device,scale)
        diagnostic[str(scale)] = info
        for label, model, discrete in [('OKHS',okhs,False),('Kernel DMD',dmd,True)]:
            matrix,linear,features = model
            f0 = features(tensor(val[:,0])).cpu().numpy()
            with np.errstate(over='ignore',invalid='ignore'):
                p = forecast(matrix,linear,f0,val[:,prefix],time,prefix,a.q,discrete)
                score = float(np.mean((p[:,~prefix]-val[:,~prefix])**2))
            if np.isfinite(score) and (label not in choices or score < choices[label][0]):
                choices[label] = (score,scale,model)
    okhs,dmd = choices['OKHS'][2],choices['Kernel DMD'][2]
    diagnostic['chosen_scale'] = {key:value[1] for key,value in choices.items()}
    json_file(out/"okhs_rank.json",diagnostic)
    def baseline(model,discrete):
        mat, linear, features = model
        f0 = features(tensor(test[:,0])).cpu().numpy()
        return forecast(mat,linear,f0,test[:,prefix],time,prefix,a.q,discrete)
    predictions = [baseline(dmd,True),baseline(okhs,False)]

    model,deep,_,best_epoch,best = train_encoder(
        train,val,time,prefix,a,out,name,seed,start,plots=True,progress_root=root)
    def mse(pred,data):
        return float(np.mean((pred[:,~prefix]-data[:,~prefix])**2))
    pred,g,linear = deep(test)
    predictions.append(pred)
    np.savez_compressed(out/'forecasts.npz',predictions=predictions,methods=METHODS,
                        gram=g,readout=linear,W=model.W.detach().cpu().numpy(),prefix=prefix)
    scores = [mse(p,test) for p in predictions]
    metrics = dict(system=name,seed=seed,best_epoch=best_epoch,validation_mse=best,
                   mse=dict(zip(METHODS,scores)),paper=dict(zip(METHODS,PAPER[name])),
                   reference_refinement_max_abs=reference_delta,elapsed_s=monotonic()-start)
    json_file(out/'metrics.json',metrics)
    fig,axes = plt.subplots(dim,1,squeeze=False,figsize=(7,3*dim))
    for d in range(dim):
        ax = axes[d,0]
        ax.plot(time,test[0,:,d],'k--',label='reference')
        for label,p in zip(METHODS,predictions):
            ax.plot(time[~prefix],p[0,~prefix,d],label=label)
        ax.axvline(cut,color='0.5',ls=':')
        ax.set(xlabel='Time',ylabel=f'x{d+1}',title=name)
        ax.legend()
    save_plot(fig,out/'forecast.png')
    return metrics



def train_encoder(train,val,time,prefix,a,out,name,seed,start,*,plots=False,progress_root=None):
    """Shared Deep OKHS pretraining. Only training and validation data enter selection."""
    device,dim = a.device,train.shape[-1]
    root = out.parent if progress_root is None else progress_root
    def tensor(x):
        return torch.as_tensor(x, device=device)
    endpoints = np.linspace(1,len(time)-1,a.ends).round().astype(int)
    nodes, weights = quadrature(train,time,time[endpoints],a.q,a.order,device)
    target = tensor(train[:,endpoints])
    initial_t = tensor(train[:,0])
    model = Model(dim,a.latent,a.width).to(device)
    # LS initialization on the initially active identity coordinates.
    integrated = torch.einsum('beqd,eq->bed',nodes,weights).reshape(-1,dim)
    model.W.data[:dim,:dim] = torch.linalg.lstsq(integrated,(target-initial_t[:,None]).reshape(-1,dim)).solution.T
    opt = torch.optim.Adam(model.parameters(),lr=a.lr)
    @torch.no_grad()
    def deep(data):
        # Integral features h are empirical occupation kernels for the learned
        # linear feature kernel K(x,y)=psi(x)^T psi(y). Fit output modes on
        # snapshots plus the corresponding full-trajectory occupation moments.
        z = model.encoder(tensor(train))
        h = torch.einsum('bqd,q->bd',model.encoder(nodes[:,-1]),weights[-1])
        moment = torch.einsum('bqd,q->bd',nodes[:,-1],weights[-1])
        # Large external datasets only need the diagonal, not a quadratic matrix.
        g = gram(lambda i,j: h[i] @ h[j].T,len(train),device) if plots or len(train)<=512 else None
        diagonal = g.diag() if g is not None else h.square().sum(1)
        normalizer = diagonal.mean().sqrt().clamp_min(1e-10)
        design = torch.cat([z.flatten(0,1), h/normalizer])
        output = torch.cat([tensor(train).flatten(0,1), moment/normalizer])
        linear = read(design.cpu().numpy(),output.cpu().numpy())
        f0 = model.encoder(tensor(data[:,0])).cpu().numpy()
        pred = forecast(model.W.detach().T.cpu().numpy(),linear,f0,data[:,prefix],time,prefix,a.q)
        return pred, None if g is None else g.cpu().numpy(),linear

    def mse(pred,data):
        return float(np.mean((pred[:,~prefix]-data[:,~prefix])**2))
    rows = []
    best = float('inf')
    for epoch in range(1,a.epochs+1):
        sums = np.zeros(2)
        for ids in torch.randperm(len(train),device=device).split(a.batch):
            z = model.encoder(target[ids])
            inte = torch.einsum('beqk,eq->bek',model.encoder(nodes[ids]),weights)
            residual = z-model.encoder(initial_t[ids])[:,None]-inte @ model.W.T
            inv = residual.square().mean()
            rec = (model.decoder(z)-target[ids]).square().mean()
            opt.zero_grad()
            (inv+rec).backward()
            opt.step()
            sums += len(ids)*np.array([inv.item(),rec.item()])
        if a.refit_w:
            with torch.no_grad():
                z = model.encoder(target) - model.encoder(initial_t)[:,None]
                h = torch.einsum('beqk,eq->bek',model.encoder(nodes),weights)
                h = h.reshape(-1,a.latent)
                y = z.reshape(-1,a.latent)
                # Ridge-stabilized conditional least squares for W in the same
                # integral loss. The penalty anchors the step to the current W.
                ridge = 1e-7 * (h*h).sum()
                eye = torch.eye(a.latent,device=device)
                update = torch.linalg.solve(h.T@h+ridge*eye,h.T@(y-h@model.W.T))
                model.W.add_(update.T)
        if epoch == 1 or epoch % a.report == 0 or epoch == a.epochs:
            score = mse(deep(val)[0],val)
            rows.append([epoch,*(sums/len(train)),score])
            with (out/'history.csv').open('a') as f:
                writer = csv.writer(f)
                if len(rows)==1:
                    writer.writerow(['epoch','integral','reconstruction','validation_mse'])
                writer.writerow(rows[-1])
            if score < best:
                best, best_epoch = score, epoch
                state = copy.deepcopy(model.state_dict())
                torch.save(state,out/'best.tmp')
                os.replace(out/'best.tmp',out/'best.pt')
            if plots:
                plot_training(rows,out)
            elapsed = monotonic()-start
            msg = f'{name} seed={seed} {epoch}/{a.epochs} elapsed={elapsed:.1f}s ETA~{elapsed*(a.epochs/epoch-1):.1f}s val={score:.3g}'
            print(msg,flush=True)
            with (root/'progress.log').open('a') as log:
                log.write(msg+'\n')
    if not np.isfinite(best):
        raise ArithmeticError('No finite validation forecast during pretraining')
    model.load_state_dict(state)
    return model,deep,rows,best_epoch,best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--systems',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,37])
    for key,value in dict(epochs=80,report=5,train=48,val=16,test=24,order=12,
                          ends=16,latent=6,width=24,batch=16).items():
        p.add_argument('--'+key,type=int,default=value)
    p.add_argument('--bandwidth-scales',type=float,nargs='+',default=[1.])
    p.add_argument('--refit-w',action='store_true')
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--q',type=float,default=.8)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    root = ROOT/'results'/a.run
    root.mkdir(parents=True,exist_ok=False)
    json_file(root/'config.json',vars(a))
    results = []
    for name in a.systems:
        for seed in a.seeds:
            results.append(run_case(name,seed,a,root))
            json_file(root/'results.json',results)


if __name__ == '__main__':
    main()
