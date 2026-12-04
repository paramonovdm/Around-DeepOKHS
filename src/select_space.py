"""Horizon-aware grouped cross-validation for invariant modal subspaces."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from modal_pool import ADDED, POOL, choices, coordinates, factors, known_data
from calibrate import source, raw_features
from dynamics import CASES, trajectories
from run import Model, ROOT

GOALS = {'reconstruct':0.,'forecast':1.,'joint':.5}


@torch.no_grad()
def datasets(case,seed,offset, *, initial_features_only=False):
    """Return physical trajectories plus dictionary values on the requested snapshots."""
    if case in ADDED:
        matrix, q, t, cut, start, xs, zs = known_data(case,seed+offset)
        if initial_features_only:
            zs = [z[:, :1] for z in zs]
        return matrix, q, t, cut, start, xs, zs
    path = source(case,seed)
    with np.load(path/'data.npz') as f:
        t = f['time']
    end,cut,lo,hi = CASES[case]
    rng = np.random.default_rng(seed+offset)
    data = trajectories(case,rng.uniform(lo,hi,(272,len(lo))),t,.8,4)
    xs = np.split(data,[96,144])
    model = Model(len(lo),6,24).double().eval()
    model.load_state_dict(torch.load(path/'best.pt',weights_only=True))
    with np.load(ROOT/'results'/'calibration'/case/f'seed-{seed}'/'calibration.npz') as f:
        spec = dict(f)
    spec['degree'] = int(spec['degree'])
    snapshots = [x[:, :1] for x in xs] if initial_features_only else xs
    zs = [raw_features(x,model,spec)@spec['basis'] for x in snapshots]
    return spec['matrix'],.8,t,cut,(end+cut)/2,xs,zs


def moments(features,output):
    # Per-trajectory sufficient statistics; each trajectory has equal weight.
    ntime = features.shape[1]
    return (features.swapaxes(1,2)@features/ntime,
            features.swapaxes(1,2)@output/ntime,
            (output**2).sum(axis=2).mean(axis=1))


def fit(g,h):
    # Scale columns before solving: a different eigenvector normalization should
    # give the same predictions. Rank-degenerate designs use a minimum-norm fit.
    s = np.sqrt(np.maximum(np.diag(g),1e-300))
    return np.linalg.pinv(g/s[:,None]/s[None,:],rcond=1e-12)@(h/s[:,None]) / s[:,None]


def score_candidate(feat,x,w,scale):
    rec,late = feat
    m0 = moments(rec,x[0])
    mh = moments(late,x[1])
    g,h,y = [(1-w)*a/scale[0]+w*b/scale[1] for a,b in zip(m0,mh)]
    total_g,total_h = g.sum(axis=0),h.sum(axis=0)
    c = fit(total_g,total_h)
    errors=[]
    for fold in np.array_split(np.arange(len(y)),4):
        local=fit(total_g-g[fold].sum(0),total_h-h[fold].sum(0))
        # Direct residuals avoid cancellation near exact reconstruction.
        errors.extend(direct((rec[fold],late[fold]),(x[0][fold],x[1][fold]),local,w,scale))
    energy=((1-w)*np.mean(np.sum((rec@c)**2,axis=-1))/scale[0]
            +w*np.mean(np.sum((late@c)**2,axis=-1))/scale[1])
    return c,np.asarray(errors),energy


def direct(features,outputs,c,w,scales):
    rec,late = [np.sum((f@c-y)**2,axis=-1).mean(axis=1)/s
                for f,y,s in zip(features,outputs,scales)]
    return (1-w)*rec+w*late


def choose(candidates):
    """Minimize cross-fitted risk, retaining the principal pair for uncertain gains."""
    base=max(candidates,key=lambda r:r['trace'])
    best=min(candidates,key=lambda r:r['cv'])
    diff=base['losses']-best['losses']
    threshold=max(.01*base['cv'],diff.std(ddof=1)/np.sqrt(len(diff)))
    return best if diff.mean()>threshold else base


def candidate_scores(eig,v,initial_features,flow,outputs,w):
    start=initial_features@v
    scales=[np.sum(y**2,axis=-1).mean() for y in outputs]
    for index, weight in enumerate((1-w, w)):
        if weight == 0:
            # An unused target may have zero energy.
            scales[index] = scales[index] or 1.
        elif not np.isfinite(scales[index]) or scales[index] <= 0:
            raise ValueError("An active target must have finite positive energy")
    records=[]
    for ids in choices(eig):
        inputs=(coordinates(start,ids),coordinates(start*flow,ids))
        if np.linalg.matrix_rank(inputs[0][:,0])<2:
            continue
        c,losses,energy=score_candidate(inputs,outputs,w,scales)
        records.append(dict(ids=ids,c=c,losses=losses,cv=losses.mean(),energy=energy,
                            trace=eig[list(ids)].real.mean()*2))
    if not records:
        raise ValueError("No nondegenerate real rank-two subspaces")
    return records,scales


def select_invariant_space(matrix,initial_features,initial_output,future_output,times,q,forecast_weight=.5,conservative=False):
    """Select using calibration trajectories only. times contains the target forecast window.

    initial_features: (trajectories, dictionary size), initial_output: (trajectories, outputs),
    future_output: (trajectories, times, outputs). Row dynamics convention.
    """
    if not 0<=forecast_weight<=1 or len(initial_features)<8:
        raise ValueError("Expected weight in [0,1] and at least eight trajectories")
    initial_features = np.asarray(initial_features)
    initial_output = np.asarray(initial_output)
    future_output = np.asarray(future_output)
    times = np.asarray(times)
    if (initial_features.ndim != 2 or initial_output.ndim != 2
            or len(initial_output) != len(initial_features) or times.ndim != 1
            or len(times) == 0 or future_output.shape !=
            (len(initial_features), len(times), initial_output.shape[1])):
        raise ValueError("Expected aligned trajectory, time and output dimensions")
    if not 0 < q <= 1 or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("Expected nonnegative finite times and 0 < q <= 1")
    eig,v=np.linalg.eig(matrix)
    records,_=candidate_scores(eig,v,initial_features[:,None],factors(times,eig,q),
                               (initial_output[:,None],future_output),forecast_weight)
    r=choose(records) if conservative else min(records,key=lambda item:item["cv"])
    return dict(eigenvalues=eig,eigenvectors=v,indices=r['ids'],readout=r['c'],q=q)


def predict_selected(model,initial_features,times):
    """No future target is required for inference."""
    start=initial_features@model['eigenvectors']
    flow=factors(times,model['eigenvalues'],model['q'])
    return coordinates(start[:,None]*flow,model['indices'])@model['readout']


def run_case(case,seed,offset):
    a,q,t,_,start,x,z = datasets(case,seed,offset)
    eig,v = np.linalg.eig(a)
    far = t>=start-1e-10
    flow = factors(t[far],eig,q)
    outs=[(s[:,:1],s[:,far]) for s in x]
    start_features=[s[:,:1]@v for s in z]
    candidates={}
    for goal,w in GOALS.items():
        group,scale=candidate_scores(eig,v,z[0][:,:1],flow,outs[0],w)
        for r in group:
            ids=r['ids']
            features=(coordinates(start_features[1],ids),coordinates(start_features[1]*flow,ids))
            r['val']=direct(features,outs[1],r['c'],w,scale).mean()
        candidates[goal]=group
    records=[]
    all_rows=[]
    selected_models=[]
    for goal,group in candidates.items():
        # Lock all selectors before evaluating any test candidate.
        winners={k: min(group,key=lambda r: sign*r[k]) for k,sign in
                 [('trace',-1),('energy',-1),('cv',1),('val',1)]}
        winners['guarded']=choose(group)
        for r in group:
            ids=r['ids']
            features=(coordinates(start_features[2],ids),coordinates(start_features[2]*flow,ids))
            for key,w in [('test',GOALS[goal]),('rec',0.),('future',1.)]:
                r[key]=direct(features,outs[2],r['c'],w,scale).mean()
            all_rows.append(dict(case=case,seed=seed,goal=goal,pair=str(tuple(map(int,ids))),
                                 **{k:r[k] for k in ['trace','energy','cv','val','rec','future','test']}))
        oracle=min(group,key=lambda r:r['test'])
        for k,r in winners.items():
            records.append(dict(case=case,seed=seed,goal=goal,rule=k,pair=str(tuple(map(int,r['ids']))),n=len(group),
                                loss=r['test'],oracle=oracle['test'],initial=r['rec'],future=r['future'],
                                hit=int(r is oracle),excess=r['test']-oracle['test']))
        for mode in ['cv','guarded']:
            sel=winners[mode]
            selected_models.append((goal+'_'+mode,sel['ids'],sel['c']))
    return records,all_rows,eig,v,selected_models


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results'/'space-selection')
    p.add_argument('--offset',type=int,default=3800000)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    writers=None
    with (args.output/'choices.csv').open('w',buffering=1) as f,(args.output/'candidates.csv').open('w',buffering=1) as h:
        for case in POOL:
            folder=args.output/case
            folder.mkdir()
            for seed in (range(18100,18116) if case in ADDED else [41,53,67]):
                rows,all_rows,eig,v,selected=run_case(case,seed,args.offset)
                if writers is None:
                    writers=[csv.DictWriter(dest,fieldnames=list(row)) for dest,row in zip([f,h],[rows[0],all_rows[0]])]
                    for writer in writers:
                        writer.writeheader()
                writers[0].writerows(rows)
                writers[1].writerows(all_rows)
                params={'eig':eig,'vectors':v,'offset':args.offset}
                for goal,ids,c in selected:
                    params[goal+'_indices']=ids
                    params[goal+'_readout']=c
                np.savez(folder/f'seed-{seed}.npz',**params)
            print(case,flush=True)


if __name__=='__main__':
    main()
