"""Initial measurement errors on ODEBench, DynaDojo and the mechanical tests."""
import argparse
from pathlib import Path
import numpy as np
import torch
from primary_fit import DEFAULT as DATA, cases, STEP
from primary_modes import contributions, options
from noise_fit import DEFAULT, LEVELS, DeepOKHS, parallel
from noise_trial import paired, metrics, write


def best_masks(terms,mask):
    # Same full-horizon projection criterion as primary_modes.choices.
    flat = terms.reshape(*terms.shape[:2],-1)
    g = flat@flat.swapaxes(1,2)
    rem = 1-mask
    vals = g.reshape(len(g),-1)@(rem[:,:,None]*rem[:,None,:]).reshape(len(rem),-1).T
    return mask[vals.argmin(axis=1)]


def modal_predictions(model,obs,t,masks):
    terms,cost = contributions(model,obs,t)
    out = {}
    for rank in (2,4):
        w = best_masks(terms,options(cost,rank))
        fixed = np.tile(masks[rank],(len(w)//len(masks[rank]),1))
        flip = (w!=fixed).any(1)
        for kind,weights in [('frozen',fixed),('adaptive',w)]:
            pred = np.einsum('bi,bitd->btd',weights,terms)
            out[rank,kind] = (pred,flip)
    if model.model.readout.shape[1]==2 and len(cost)<6:
        # Separate diagnostic for the unique fastest growing real eigenvalue.
        eig = np.linalg.eigvals(model.model.matrix.detach().numpy())
        keep = eig[eig.imag>=0]
        i = keep.real.argmax()
        if keep[i].imag==0 and keep[i].real>0:
            out[0,'omit_leading'] = (terms.sum(axis=1)-terms[:,i],None)
    return out


def task(job):
    group,case,seed,root = job
    torch.set_num_threads(1)
    folder = DATA/'runs'/f'{case}-{seed}'
    model = DeepOKHS.load(folder/'fit'/'model.pt')
    with np.load(folder/'norm.npz') as f:
        mu,scale = f['mu'],f['std']
    name = case if group!='dojo' else case.split('_')[0]+'_'+str(seed)
    data = np.load(DATA/'input'/f'{name}.npz')
    rows = []
    for slot,split in enumerate(('id','ood') if group=='dojo' else ('test',)):
        y = data[split]
        t = np.arange(y.shape[1])*STEP
        n = len(y)
        init = (y[:,0]-mu)/scale
        index = sum((i+1)*ord(c) for i,c in enumerate(case))
        eps = paired(np.random.default_rng([9203,index,slot,seed]),init.shape,
                     64 if group=='ode' else 16)
        masks = {}
        if group!='ode':
            with np.load(folder/'selection.npz') as sel:
                for rank in (2,4):
                    masks[rank] = sel['individual'+str(rank)][slot*n:(slot+1)*n]
        base = {}
        for pct in LEVELS:
            obs = init[None]+pct/100*eps if pct else init[None]
            flat = obs.reshape(-1,obs.shape[-1])
            full = model.predict(flat[:,None],time=t)
            runs = {(0,'full'):(full,None)}
            if masks:
                runs.update(modal_predictions(model,flat,t[1:],masks))
            for (rank,kind),(pred,flip) in runs.items():
                p = (mu+scale*pred).reshape(len(obs),n,len(t)-1,-1)
                if not pct:
                    base[rank,kind] = p[0]
                    if kind=='full':
                        saved = np.load(folder/'forecast.npz')[split+'_Deep']
                        np.testing.assert_allclose(p[0],saved,rtol=1e-7,atol=1e-8)
                for h in ((50,200) if group=='ham' else (len(t)-1,)):
                    r,_,_ = metrics(p[:,:,:h],base[rank,kind][:,:h],y[:,1:h+1],scale)
                    success = ''
                    if group=='ode':
                        # Standard score on the whole trajectory with the measured start.
                        err = np.sum((p-y[:,1:])**2,axis=(1,2,3))+np.sum(
                            ((obs-init)*scale)**2,axis=(1,2))
                        den = np.sum((y-y.mean(1,keepdims=True))**2)
                        success = np.mean(err<.1*den)
                    rows.append(dict(group=group,case=case,seed=seed,split=split,h=h,
                             rank=rank,method=kind,pct=pct,success=success,
                             switch=100*flip.mean() if flip is not None else '',**r))
    write(root/'draws'/f'{group}-{case}-{seed}.csv',rows)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    (args.root/'draws').mkdir(parents=True,exist_ok=True)
    jobs = [(g,c,s,args.root) for g in ('ham','dojo','ode') for c,s in cases(g)
            if g!='dojo' or c.endswith('_256')]
    results = parallel(task,jobs,args.workers)
    write(args.root/'external.csv',[r for pack in results for r in pack])
