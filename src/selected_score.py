"""Compare the selected checkpoints and all baselines on paired unseen initial states."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from calibrate import Q, source
from dynamics import CASES, trajectories
from joint_trial import JOBS, inputs
from joint_okhs import TrainingBatch, calibrated_model
from limited_okhs import load_model
from limited_diagnostics import whitened_error
from operators import forecast
from run import ROOT
from selected_okhs import Reference, Selected, load_selected
from selected_trial import RULES, parallel

SPLITS = dict(new=71000000,repeat=74000000,archive=31200000)


def errors(y, truth):
    return np.mean((y-truth)**2,axis=(-2,-1))


def diagnostics(models, truth, t, cut, base):
    """Use the same states for every subset; whiten separately in its own coordinates."""
    series = {key:[] for key in models}
    for part in np.array_split(truth,8):
        batch = TrainingBatch(part,t,cut,base)
        for key,(m,w,q) in models.items():
            z = m.encode(batch.target,batch.fixed_target)
            integral = torch.einsum('beqk,eq->bek',m.encode(batch.nodes,batch.fixed_nodes),batch.weights)
            r = z-m.encode(batch.x[:,:1])-integral@w
            series[key].append((z.flatten(0,1).numpy(),r.flatten(0,1).numpy()))
    result = {}
    for key,pieces in series.items():
        z,r = [np.concatenate(v) for v in zip(*pieces)]
        q = models[key][2]
        full = whitened_error(z,r)
        subsets = [whitened_error(z@a,r@a) for a in q.numpy()] if q is not None else [full]
        result[key] = (full,np.array(subsets))
    return result


@torch.no_grad()
def evaluate(job):
    case,seed,root = job
    torch.set_num_threads(1)
    folder = root/case/str(seed)
    old = ROOT/'results'/'limited'/case/str(seed)
    x,v,t = inputs(case,seed)
    _,cut,lo,hi = CASES[case]
    past = t<=cut+1e-12
    n = int(past.sum())
    tx,tv,tt = map(torch.from_numpy,(x,v,t))
    proxy = Reference(x,n)
    base = calibrated_model(case,seed)
    full = calibrated_model(case,seed)
    full.load_state_dict(torch.load(ROOT/'results'/'joint'/case/str(seed)/'joint'/'weights.pt',
                                    weights_only=True,map_location='cpu'))
    with np.load(source(case,seed)/'forecasts.npz') as record:
        w,c = record['W'].T,record['readout']
        def classic(obs):
            z = base.net.encoder(torch.from_numpy(obs[:,0])).numpy()
            return forecast(w,c,z,obs,t,past,Q)
        with np.load(source(case,seed)/'data.npz') as data:
            np.testing.assert_allclose(classic(data['test'][:,:n]),record['predictions'][2],
                                       rtol=1e-7,atol=1e-9)
    old_models = {'calibrated':base,'full':full}
    banks,global_ids = {},{}
    ranks = [k for k in (2,4) if k<len(base.matrix)]
    for k in ranks:
        old_models[k,'limited'] = load_model(case,seed,old/f'joint{k}'/'weights.pt')
        for name,source_model in [('before',base),('posthoc',full)]:
            m = Selected(source_model,k)
            initial = m.initialize(tx,tv,tt,n)
            banks[k,name] = m
            global_ids[k,name] = int(initial.argmin())
        for rule in RULES:
            m,obj = load_selected(folder/str(k)/rule/'weights.pt')
            assert (obj['case'],obj['seed'],obj['rule'],obj['rank'])==(case,seed,rule,k)
            banks[k,rule] = m
        y,_,_,_ = banks[k,'utility'].run(tv[:,:n],tt,'utility',proxy(v[:,0]))
        global_ids[k,'utility'] = int((y[:,:,n:]-tv[:,n:]).square().mean((1,2,3)).argmin())
    rows = []
    for split,offset in SPLITS.items():
        rng = np.random.default_rng(offset+list(CASES).index(case))
        truth = trajectories(case,rng.uniform(lo,hi,(512,len(lo))),t,Q,4)
        obs = truth[:,:n].copy()
        known = torch.from_numpy(obs)
        target = truth[:,n:]
        ref = proxy(obs[:,0])
        examples = dict(time=t,known=n,truth=truth[:6])
        original = classic(obs)[:,n:]
        common = dict(original=errors(original,target),reference=errors(ref.numpy(),target))
        inspect,choices,stats = {},{},{}
        for key,m in old_models.items():
            pred = m.predict(known,tt).numpy()[:,n:]
            common[key] = errors(pred,target)
            examples[str(key)] = pred[:6]
            inspect[key] = m,m.matrix,None
        for (k,name),m in banks.items():
            rule = name if name in RULES else 'utility'
            y,idx,w_now,q = m.run(known,tt,rule,ref)
            candidates = y[:,:,n:].numpy()
            loss = errors(candidates,target)
            inspect[k,name] = m.base,w_now,q
            def add(label,indices):
                key = k,label
                choices[key] = (name,indices)
                if indices is None:
                    stats[key] = loss.mean(0)
                else:
                    stats[key] = loss[indices,np.arange(len(obs))]
                    examples[f'{k}_{label}'] = candidates[indices[:6],np.arange(6)]
            add(name,None if idx is None else idx.numpy())
            if name in ('utility','before'):
                add('global' if name=='utility' else 'start',
                    np.full(len(obs),global_ids[k,name]))
                add('oracle_'+name,loss.argmin(0))
            if name in ('spectral','random','loo'):
                add(name+'_reselect',errors(candidates,ref.numpy()).argmin(0))
            if name=='utility':
                examples[f'{k}_ids'] = m.ids.numpy()
                examples[f'{k}_generator'] = m.matrices()[1].numpy()
                examples[f'{k}_choices'] = idx.numpy()
                examples[f'{k}_all_mse'] = loss
            del y,candidates,loss
        if split=='archive':
            with np.load(old/'new.npz') as saved:
                np.testing.assert_array_equal(saved['x0'],obs[:,0])
                for key,archive in [('calibrated','baseline'),('full','full')]:
                    np.testing.assert_allclose(common[key],saved[archive],rtol=1e-6,atol=1e-14)
                for k in ranks:
                    np.testing.assert_allclose(common[k,'limited'],saved[f'joint{k}'],rtol=1e-6,atol=1e-14)
                    np.testing.assert_allclose(stats[k,'start'],saved[f'start{k}'],rtol=1e-5,atol=1e-13)
        diag = diagnostics(inspect,truth,t,cut,base) if split=='new' else {}
        for k in ranks:
            out = folder/str(k)
            methods = {key:value for key,value in common.items() if isinstance(key,str)}
            methods['limited'] = common[k,'limited']
            methods.update({label:value for (rank,label),value in stats.items() if rank==k})
            extra = {}
            for label,err in methods.items():
                if not np.isfinite(err).all():
                    raise ArithmeticError((case,seed,k,label))
                row = dict(case=case,seed=seed,k=k,split=split,method=label,mse=err.mean(),
                           candidates='',distinct='',defect='',full_defect='')
                if (k,label) in choices:
                    name,ids = choices[k,label]
                    key = k,name
                    size = len(banks[key].ids)
                    probs = np.ones(size)/size if ids is None else np.bincount(ids,minlength=size)/len(obs)
                    row.update(candidates=size,distinct=int(np.count_nonzero(probs)))
                    if ids is not None:
                        extra['ids_'+label] = ids
                    if key in diag:
                        row.update(defect=probs@diag[key][1],full_defect=diag[key][0])
                        extra['defect_'+name] = diag[key][1]
                else:
                    key = (k,label) if label=='limited' else label
                    if key in diag:
                        row['defect'] = diag[key][0]
                rows.append(row)
            np.savez_compressed(out/f'{split}.npz',x0=obs[:,0],**methods,**extra)
        if split=='new':
            np.savez_compressed(folder/'examples.npz',**examples)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'selected')
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    jobs = [(c,s,args.root) for c,s in JOBS]
    for c,s,root in jobs:
        for k in (2,4):
            if k>=len(calibrated_model(c,s).matrix):
                continue
            for name in RULES:
                if not (root/c/str(s)/str(k)/name/'fit.json').is_file():
                    p.error(f'Incomplete {c}/{s}/{k}/{name}')
    results = parallel(evaluate,jobs,args.workers)
    with (args.root/'scores.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=results[0][0])
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)
