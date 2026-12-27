"""Differentials of the fixed direct Deep OKHS predictor, in column convention."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from deep_okhs import DeepOKHS, ROOT
from joint_okhs import flow


def prior_derivative(m, x):
    """Return D(initial_map^T encode) for a single state including the NumPy polynomial path."""
    x = torch.as_tensor(x,dtype=torch.float64)
    if x.ndim!=1:
        raise ValueError('One state expected')
    p = int(m.spec['degree'])
    ids = [k for k in product(range(p+1),repeat=len(x)) if sum(k)<=p] if p else []
    weights = {name:(w+delta/m.encoder_scale).detach()
               for (name,w),delta in zip(m.net.encoder.named_parameters(),m.shifts)}
    def prior(u):
        z = torch.func.functional_call(m.net.encoder,weights,u)
        if p:
            s = (u-torch.as_tensor(m.spec['center']))/torch.as_tensor(m.spec['scale'])
            table = [torch.ones_like(s),s]
            for _ in range(2,p+1):
                table.append(2*s*table[-1]-table[-2])
            terms = torch.stack(table)[torch.tensor(ids),torch.arange(len(x))].prod(dim=1)
            z = torch.cat((terms,z))
        return z@m.basis@m.initial_map.detach()
    with torch.no_grad():
        expected = m.encode(x[None])[0]@m.initial_map
        torch.testing.assert_close(prior(x),expected,rtol=1e-8,atol=1e-9)
    return torch.func.jacfwd(prior)(x).numpy()


@torch.no_grad()
def operators(model,time):
    """Observation and output maps H, G, linear smoother K and prior weight R."""
    m = model.model
    t = np.asarray(time,dtype=float)
    if (t.ndim!=1 or len(t)<=model.known or not np.all(np.diff(t)>0)
            or not np.array_equal(t[:model.known],model.time[:model.known]) or not m.anchor>0):
        raise ValueError('Use the trained prefix grid and a positive anchor')
    transfer = (flow(m.matrix,torch.from_numpy(t),m.q)@m.readout).transpose(1,2).numpy()
    h = transfer[:model.known].reshape(-1,len(m.matrix))
    g = transfer[model.known:]
    lam = m.anchor*max(1.,np.linalg.norm(h,2)**2)
    eye = np.eye(len(m.matrix))
    normal = h.T@h+lam*eye
    k = np.linalg.solve(normal,h.T)
    r = np.linalg.solve(normal,lam*eye)
    return h,g,k,r,lam


def differential(model,x,k,r):
    d = k.copy()
    d[:,:len(x)] += r@prior_derivative(model.model,x)
    return d


def physical_gain(name,y0,t):
    """Exact oscillator sensitivity, or independent integration of pendulum variational ODE."""
    if name=='spring':
        return 1.
    if name!='pendulum':
        raise ValueError(name)
    def rhs(_,u):
        q,p = u[:2]
        a = np.array([[0.,2.],[-1.5*np.cos(q),0.]])
        return np.r_[2*p,-1.5*np.sin(q),(a@u[2:].reshape(2,2)).ravel()]
    sol = solve_ivp(rhs,(0,t),np.r_[y0,np.eye(2).ravel()],method='DOP853',
                    rtol=1e-11,atol=1e-13)
    if not sol.success:
        raise ArithmeticError(sol.message)
    return np.linalg.norm(sol.y[2:,-1].reshape(2,2),2)


def evaluate(name,seed):
    mech = name in ('spring','pendulum')
    if mech:
        root = ROOT/'results'/'primary'
        run = root/'runs'/f'{name}-{seed}'
        model = DeepOKHS.load(run/'fit'/'model.pt')
        with np.load(run/'norm.npz') as n:
            mu,std = n['mu'],n['std']
        raw = np.load(root/'input'/f'{name}.npz')['test'][:,:1]
        x = (raw-mu)/std
        time = np.arange(201)*.05
        steps = (50,200)
    else:
        name = name.removeprefix('diploma_')
        model = DeepOKHS.load(ROOT/'results'/'ready'/'models'/f'{name}-{seed}.pt')
        time = model.time
        x = np.load(ROOT/'results'/'joint'/name/str(seed)/'fresh.npz')['truth'][:32,:model.known]
        std = np.ones(x.shape[-1])
        steps = (len(time)-model.known,)
    h,g,k,r,lam = operators(model,time)
    d = len(std)
    a = np.stack([differential(model,z[0],k,r) for z in x])
    eig = np.linalg.eigvals(model.model.matrix.detach().numpy())
    for step in steps:
        j = step-1
        t = time[model.known+j]
        jac = (g[j]@a)*std[:,None]/np.tile(std,model.known)
        _,s,vh = np.linalg.svd(jac,full_matrices=False)
        gain = s[:,0]
        # Compare analytic derivative to central differences along worst directions.
        eps = 1e-5
        delta = eps*vh[:,0].reshape(x.shape)/std
        def value(y):
            return model.predict(y,time=time)[:,j]*std
        fd = (value(x+delta)-value(x-delta))/(2*eps)
        df = (jac@vh[:,0,:,None]).squeeze(-1)
        err = np.linalg.norm(fd-df,axis=1)/np.maximum(1.,gain)
        # Exact excess per-component MSE for unit-variance noise after the first state.
        noise = np.linalg.norm(g[j]@k[:,d:],'fro')**2/d if model.known>1 else None
        true = [physical_gain(name,y[0],t) for y in raw] if mech else None
        without = None
        if mech and name=='pendulum':
            # Remove the spectral projector for the unique, simple leading real root.
            mat = model.model.matrix.detach().numpy().T
            ev,v = np.linalg.eig(mat)
            order = ev.real.argsort()
            i = order[-1]
            assert ev[i].imag==0 and ev[i].real>ev[order[-2]].real+1e-3
            proj = np.outer(v[:,i],np.linalg.inv(v)[i]).real
            np.testing.assert_allclose(mat@proj,ev[i].real*proj,atol=1e-10)
            observed = model.model.readout.detach().numpy().T
            leading = np.exp(t*ev[i].real)*(observed@proj)
            rest = ((g[j]-leading)@a)*std[:,None]/std
            without = np.median(np.linalg.norm(rest,axis=(1,2),ord=2))
        yield dict(group='mechanics' if mech else 'diploma',case=name,seed=seed,
                   q=model.model.q,known=model.known,step=step,time=t,lam=lam,
                   n=len(x),median_gain=np.median(gain),max_gain=max(gain),
                   median_true=np.median(true) if mech else None,
                   max_scaled_fd_error=max(err),late_noise_mse_factor=noise,
                   max_real_part=max(eig.real),median_gain_without_leading=without)


def main(out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    tasks = [(name,i) for name in ('spring','pendulum') for i in (41,53,67)]
    for f in sorted((ROOT/'results'/'ready'/'models').glob('*.pt')):
        name,i = f.stem.rsplit('-',1)
        tasks.append(('diploma_'+name,int(i)))
    with (out/'sensitivity.csv').open('w',newline='',buffering=1) as fp:
        writer = None
        for j,task in enumerate(tasks,1):
            for row in evaluate(*task):
                if writer is None:
                    writer = csv.DictWriter(fp,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
            print(f'{j}/{len(tasks)} {task}',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
