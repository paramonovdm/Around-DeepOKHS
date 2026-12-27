"""Equivalent full-data Deep OKHS calibration for large DeepKoopman splits."""
import argparse
import csv
from itertools import product
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from calibrate import raw_features, predict, mse
from operators import quadrature
from polynomial_trial import refine
from joint_okhs import JointModel
from deep_okhs import DeepOKHS
from run import Model
from papers_dk import DEFAULT, CASES, grid, read_split


def compress(r,block):
    # Orthogonal transforms of all columns preserve their joint least-squares problems.
    return np.linalg.qr(block if r is None else np.vstack((r,block)),mode='r')


@torch.no_grad()
def statistics(x,t,net,block=192,verbose=True):
    lo,hi = x.min((0,1)),x.max((0,1))
    spec = dict(degree=5,center=(hi+lo)/2,scale=np.maximum((hi-lo)/2,1e-10))
    ends = np.unique(np.linspace(1,len(t)-1,32).round().astype(int))
    snap = moments = None
    start = monotonic()
    for first in range(0,len(x),block):
        xx = x[first:first+block]
        z = raw_features(xx,net,spec)
        all_snap = np.concatenate((z,xx),axis=-1)
        snap = compress(snap,all_snap.reshape(-1,all_snap.shape[-1]))
        nodes,w = quadrature(xx,t,t[ends],1.,20,'cpu')
        h = np.einsum('beqa,eq->bea',raw_features(nodes.numpy(),net,spec),w.numpy(),optimize=True)
        pair = np.concatenate((h,z[:,ends]-z[:,:1]),axis=-1)
        moments = compress(moments,pair.reshape(-1,pair.shape[-1]))
        if verbose and (first//block%10==0 or first+block>=len(x)):
            done = min(first+block,len(x))
            print(f'QR {done}/{len(x)} ETA {(monotonic()-start)*(len(x)/done-1):.1f}s',flush=True)
    return spec,snap,moments


@torch.no_grad()
def search(d,stats,degree):
    spec,snap,moments = stats
    x,net = d['x'],d['model']
    dim = x.shape[-1]
    powers = [sum(p) for p in product(range(6),repeat=dim) if sum(p)<=5]
    # raw_features at degree zero consists only of the six encoder outputs.
    cols = [j for j,p in enumerate(powers) if degree and p<=degree]+list(range(len(powers),len(powers)+6))
    flat = snap[:,cols]
    _,s,vh = np.linalg.svd(flat,full_matrices=False)
    keep = s>s[0]*1e-7
    basis = (vh[keep].T*(np.sqrt(len(x)*x.shape[1])/s[keep]))[:,:28]
    h = moments[:,cols]@basis
    y = moments[:,np.array(cols)+len(powers)+6]@basis
    flat = flat@basis
    records = []
    for rank in sorted({min(k,basis.shape[1]) for k in (3,6,10,16,22,28)}):
        u,sv,vt = np.linalg.svd(h[:,:rank],full_matrices=False)
        target = u.T@y[:,:rank]
        c = np.linalg.lstsq(flat[:,:rank],snap[:,-dim:],rcond=1e-10)[0]
        for reg in (1e-10,1e-6,1e-3):
            a = (vt.T*(sv/(sv**2+reg*sv[0]**2)))@target
            obj = dict(spec,degree=degree,basis=basis[:,:rank],readout=c,matrix=a,label=f'd{degree}-r{rank}-reg{reg}')
            try:
                with np.errstate(over='ignore',invalid='ignore'):
                    score = mse(predict(obj,net,d['val'],d['t'],d['p'],1.),d['val'],d['p'])
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                score = np.inf
            records.append((obj['label'],score))
            if score<d['score']:
                d.update(score=score,best=obj)
    return records


@torch.no_grad()
def calibrate(root,name,x,v,t):
    folder = root/'dk'/name
    net = Model(x.shape[-1],6,24).double().eval()
    net.load_state_dict(torch.load(folder/'encoder'/'best.pt',map_location='cpu',weights_only=True))
    with np.load(folder/'pretrained.npz') as a:
        original = dict(degree=0,basis=np.eye(6),matrix=net.W.detach().T.numpy().copy(),
                        readout=a['readout'],label='original')
        d = dict(x=x,val=v,t=t,p=t==0,model=net,best=original,score=float(a['score']),q=1.)
    stats = statistics(x,t,net)
    start = monotonic()
    with (folder/'search.csv').open('w',buffering=1) as f:
        w = csv.writer(f)
        w.writerow(['candidate','validation_mse'])
        w.writerow(['original',d['score']])
        for j in range(6):
            w.writerows(search(d,stats,j))
            print(f'degree {j}/5 best {d["best"]["label"]} val {d["score"]:.6g} ETA {(monotonic()-start)*(5-j)/(j+1):.1f}s',flush=True)
    spec = d['best']
    np.savez(folder/'dictionary.npz',**spec)
    params,trace = refine(d,spec)
    np.savetxt(folder/'calibration.csv',trace,delimiter=',',header='iteration,anchor,mse',comments='')
    model = DeepOKHS(JointModel(net,spec,params,q=1.),t,1)
    model.save(folder/'calibrated.pt')
    print('calibrated',len(trace),min(a[2] for a in trace),flush=True)


def run(root,name):
    folder = root/'dk'/name
    if (folder/'model.pt').exists():
        return
    x,v,t = read_split(root,name,'train'),read_split(root,name,'val'),grid(name)
    if not (folder/'calibrated.pt').exists():
        calibrate(root,name,x,v,t)
    from papers_joint import train
    model = DeepOKHS.load(folder/'calibrated.pt')
    train(model.model,x,v,t,folder)
    model.save(folder/'model.pt')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--name',choices=list(CASES),required=True)
    p.add_argument('--threads',type=int,default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run(a.root,a.name)
