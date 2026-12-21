"""Independent Deep OKHS fits and matching calibrated dictionaries for the 2+2 study."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch

from calibrate import Q, search, predict, mse, source
from dynamics import CASES
from joint_okhs import JointModel, calibrated_model
from operators import quadrature
from polynomial_trial import refine, load as load_polynomial
from run import run_case, ROOT, Model, json_file
from selected_trial import parallel

OLD = (41,53,67)
FRESH = (83,97,109)
JOBS = [(case,seed) for seed in (*OLD,*FRESH) for case in CASES]
DEFAULT = ROOT/'results'/'common-pair'


def raw_path(case,seed,root):
    return source(case,seed) if seed in OLD else root/'independent'/case/f'seed-{seed}'


def data(case,seed,root):
    with np.load(raw_path(case,seed,root)/'data.npz') as f:
        return f['train'],f['validation'],f['time']


def network(path,dim):
    model = Model(dim,6,24).double().eval()
    model.load_state_dict(torch.load(path/'best.pt',weights_only=True,map_location='cpu'))
    return model


@torch.no_grad()
def calibrate_new(case,seed,root):
    path = raw_path(case,seed,root)
    x,v,t = data(case,seed,root)
    net = network(path,x.shape[-1])
    p = t<=CASES[case][1]+1e-12
    ends = np.linspace(1,len(t)-1,32).round().astype(int)
    nodes,weights = quadrature(x,t,t[ends],Q,20,'cpu')
    with np.load(path/'forecasts.npz') as f:
        old = dict(degree=0,basis=np.eye(6),matrix=f['W'].T.copy(),readout=f['readout'],label='original')
    score = mse(predict(old,net,v,t,p),v,p)
    d = dict(model=net,x=x,val=v,t=t,p=p,nodes=nodes.numpy(),w=weights.numpy(),ends=ends,
             original=old,best=old,initial_score=score,score=score)
    pool = []
    for degree in range(6):
        search(d,degree,collect=pool)
    spec = d['best']
    if len(spec['matrix'])<=4:
        def six():
            return [(loss,s) for loss,s in pool if s['degree']==2 and len(s['matrix'])==6]
        if not six():
            search(dict(d),2,collect=pool,svd_rtol=1e-10)
        spec = min(six(),key=lambda row:row[0])[1]
    params,trace = refine(d,spec)
    np.savez(path/'spec.npz',**spec)
    np.savez(path/'params.npz',**params)
    np.savetxt(path/'calibration.csv',trace,delimiter=',',header='iteration,anchor,mse',comments='')
    json_file(path/'ready.json',dict(case=case,seed=seed,best=d['best']['label'],used=spec['label'],
                                     rank=len(spec['matrix'])))


def base(case,seed,root):
    if seed in OLD:
        m = calibrated_model(case,seed)
        if len(m.matrix)>4:
            return m
        return load_polynomial(case,seed,ROOT/'results'/'polynomials','six2',trained=False)
    path = raw_path(case,seed,root)
    net = network(path,len(CASES[case][2]))
    with np.load(path/'spec.npz') as s,np.load(path/'params.npz') as p:
        spec = dict(s)
        spec['degree'] = int(spec['degree'])
        return JointModel(net,spec,dict(p))


def config():
    cfg = json.loads((ROOT/'results'/'comparison'/'config.json').read_text())
    cfg.update(device='cpu',systems=list(CASES),seeds=list(FRESH),run='independent')
    return cfg


def pretrain(job):
    case,seed,root = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    path = raw_path(case,seed,root)
    if seed not in FRESH:
        raise ValueError('Only fresh seeds may be trained here')
    if (path/'ready.json').exists():
        return
    if not (path/'metrics.json').is_file():
        run_case(case,seed,SimpleNamespace(**config()),root/'independent')
    calibrate_new(case,seed,root)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    (args.root/'independent').mkdir(exist_ok=True,parents=True)
    json_file(args.root/'independent'/'config.json',config())
    parallel(pretrain,[(c,s,args.root) for c,s in JOBS if s in FRESH],args.workers)
