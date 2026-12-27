"""Distinguish changed initial states, sensor noise and roundoff in amplitude fitting."""
import argparse
from pathlib import Path
import numpy as np
import torch
from dynamics import trajectories
from stability_check import differential
from noise_fit import JOBS,DEFAULT,parallel,rng_for,run_dir,DeepOKHS,Q
from noise_trial import archive,clean_data,Predictor,paired,write


def rms(z):
    return np.sqrt(np.mean(z*z))


@torch.no_grad()
def amplitude_output(sim,x,precision,solver):
    # Keep the flow, nonlinear features and fitted weights fixed. Vary only the solve.
    net = sim.model.model
    prior = (net.encode(torch.from_numpy(x[:,0]))@net.initial_map).numpy()
    h = sim.h.astype(precision)
    b = x.reshape(len(x),-1).astype(precision)-prior.astype(precision)@h.T
    eye = np.eye(h.shape[1],dtype=precision)
    if solver=='normal':
        change = np.linalg.solve(h.T@h+precision(sim.lam)*eye,h.T@b.T)
    else:
        aug = np.vstack([h,precision(np.sqrt(sim.lam))*eye])
        rhs = np.vstack([b.T,np.zeros((len(eye),len(x)),dtype=precision)])
        q,r = np.linalg.qr(aug,mode='reduced')
        change = np.linalg.solve(r,q.T@rhs)
    return np.einsum('bi,tdi->btd',prior+change.T,sim.g)


def check(job):
    case,seed,root = job
    torch.set_num_threads(1)
    _,t,y,scale = clean_data(case,seed)
    model = archive(case,seed)
    sim = Predictor(model,t)
    single = Predictor(DeepOKHS.load(run_dir(root,case,seed,'single',0.)/'model.pt'),t)
    n = model.known
    x = y[:,:n]
    base = sim(x)
    fp = []
    for dtype in (np.float64,np.float32):
        for solver in ('normal','qr'):
            try:
                z = amplitude_output(sim,x,dtype,solver)
                delta = 100*rms((z-base)/scale)
            except np.linalg.LinAlgError:
                delta = np.inf
            fp.append(dict(case=case,seed=seed,dtype=dtype.__name__,solver=solver,
                           cond=np.linalg.cond(sim.h.T@sim.h+sim.lam*np.eye(len(sim.r))),
                           shift=delta))
    # Exact RMS gain and a central difference for the same norm and direction.
    directions,local = [],[]
    for point in x[:32]:
        jac = sim.g@differential(model,point[0],sim.k,sim.r)
        jac = jac*np.tile(scale,n)/scale[:,None]
        j = jac.reshape(-1,n*len(scale))
        u,s,v = np.linalg.svd(j,full_matrices=False)
        directions.append(v[0].reshape(point.shape)*np.sqrt(point.size))
        local.append(s[0]*np.sqrt(point.size/len(j)))
    worst = []
    for pct in (.001,.1,1.,5.):
        d = np.asarray(directions)*scale*pct/100
        both = sim(np.stack((x[:32]+d,x[:32]-d)))
        val = 100*np.sqrt(np.mean(((both-base[:32])/scale)**2,axis=(0,2,3)))/pct
        worst.append(dict(case=case,seed=seed,pct=pct,median_gain=np.median(val),
                          local_gain=np.median(local),max_gain=val.max(),
                          max_scaled_gap=np.max(abs(val-local)/np.maximum(1.,local))))
    # One perturbation of the physical state generates an entire new trajectory.
    # Both forecasts are compared on the same future interval.
    a = y[:64]
    eps = paired(rng_for(case,seed,5),a[:,0].shape,4)
    rows = []
    for pct in (.001,.1,1.):
        diff = eps*scale*(pct/100)
        changed = trajectories(case,(a[:,0]+diff).reshape(-1,len(scale)),t,Q,4)
        changed = changed.reshape(len(eps),*a.shape)
        ref = changed[:,:,n:]-a[:,n:]
        for key,p in [('history',sim(changed[:,:,:n])-base[:64]),
                      ('single',single(changed[:,:,:1])[:,:,n-1:]-single(a[:,:1])[:,n-1:])]:
            size = rms(diff/scale)
            rows.append(dict(case=case,seed=seed,mode=key,pct=pct,
                             true_gain=rms(ref/scale)/size,pred_gain=rms(p/scale)/size,
                             response_error=rms((p-ref)/scale)/size,
                             ratio=rms(p/scale)/rms(ref/scale)))
    return fp,worst,rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    packs = parallel(check,[(c,s,args.root) for c,s in JOBS],args.workers)
    for name,group in zip(('precision','worst','physical'),zip(*packs)):
        write(args.root/(name+'.csv'),[r for block in group for r in block])
