"""The existing joint objective evaluated in slices, with one full LBFGS update."""
import csv
from time import monotonic
import numpy as np
import torch

from operators import quadrature
from run import json_file


class Chunk:
    def __init__(self,model,x,t):
        self.x = torch.from_numpy(x)
        self.t = torch.from_numpy(t)
        ends = np.linspace(1,len(t)-1,16).round().astype(int)
        self.y = self.x[:,ends]
        self.nodes,self.w = quadrature(x,t,t[ends],model.q,12,'cpu')
        # Integration and a constant linear projection commute. Cache only integrals
        # of fixed polynomials. The neural features must be recomputed at each step.
        with torch.no_grad():
            self.fixed_int = torch.einsum('beqp,eq->bep',model.polynomials(self.nodes),self.w)
            self.fixed_target = model.polynomials(self.y).contiguous()

    def losses(self,m):
        p = m.predict(self.x[:,:1],self.t)
        forecast = (p[:,1:]-self.x[:,1:]).square().mean()
        z = m.encode(self.y,self.fixed_target)
        params = {key:w+delta/m.encoder_scale for (key,w),delta in zip(m.net.encoder.named_parameters(),m.shifts)}
        neural = torch.func.functional_call(m.net.encoder,params,self.nodes)
        hidden = torch.einsum('beqk,eq->bek',neural,self.w)
        integral = torch.cat((self.fixed_int,hidden),dim=-1)@m.basis
        residual = z-m.encode(self.x[:,:1])-integral@m.matrix
        return torch.stack((forecast,residual.square().mean(),(z@m.decoder-self.y).square().mean()))


def reduce_losses(chunks,m,weights=None):
    count = sum(len(c.x) for c in chunks)
    total = torch.zeros(3,dtype=torch.float64)
    for c in chunks:
        losses = c.losses(m)*(len(c.x)/count)
        total += losses.detach()
        if weights is not None:
            loss = losses@weights
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite joint objective')
            loss.backward()
    return total


def train(m,x,v,t,folder,steps=80,block=384):
    dest = folder/'joint'
    dest.mkdir(exist_ok=True)
    parts = [Chunk(m,x[i:i+block],t) for i in range(0,len(x),block)]
    val = torch.from_numpy(v)
    for key,p in m.named_parameters():
        p.requires_grad_(not key.startswith('net.'))
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.LBFGS(params,line_search_fn='strong_wolfe',max_iter=5,history_size=30,tolerance_change=1e-12)
    with torch.no_grad():
        start = reduce_losses(parts,m)
        scale = start.clone().clamp_min(1e-18)
        scale[2] = max(scale[2],1e-4*sum(c.y.square().mean()*len(c.x) for c in parts)/len(x))
        weights = torch.tensor([1.,.05,.05],dtype=torch.float64)/scale

    def closure():
        opt.zero_grad()
        return reduce_losses(parts,m,weights)@weights

    best,stale,stop = np.inf,0,None
    begin = monotonic()
    with (dest/'history.csv').open('w',buffering=1) as f:
        log = csv.writer(f)
        log.writerow(['iteration','train_mse','integral','reconstruction','validation_mse','seconds'])
        for i in range(0,steps+1,5):
            if i:
                try:
                    opt.step(closure)
                except (ArithmeticError,torch.linalg.LinAlgError) as exc:
                    stop = str(exc)
                    break
            with torch.no_grad():
                y = m.predict(val[:,:1],parts[0].t)[:,1:]
                score = (y-val[:,1:]).square().mean().item()
                losses = reduce_losses(parts,m).tolist() if i else start.tolist()
            elapsed = monotonic()-begin
            log.writerow([i,*losses,score,elapsed])
            eta = f'{elapsed*(steps/i-1):.1f}s' if i else '...'
            print(f'joint {i}/{steps} elapsed {elapsed:.1f}s ETA {eta} val {score:.8g}',flush=True)
            if score<best:
                selected,best,stale = i,score,0
                torch.save(m.state_dict(),dest/'weights.pt')
            else:
                stale += 1
            if stale>=5:
                break
    if not np.isfinite(best):
        raise ArithmeticError('No valid joint weights')
    m.load_state_dict(torch.load(dest/'weights.pt',weights_only=True,map_location='cpu'))
    json_file(dest/'fit.json',dict(iteration=selected,validation=best,initial=start.tolist(),stop=stop))
