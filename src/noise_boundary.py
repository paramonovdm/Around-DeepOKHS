"""Post-hoc check for a real jump when reselecting a rank-two spectral block."""
import argparse
from pathlib import Path
import numpy as np
import torch
from noise_external import DATA, DEFAULT, DeepOKHS, STEP, contributions, options, paired, write


def run(root):
    case,seed = 'lorenz_256',41
    folder = DATA/'runs'/f'{case}-{seed}'
    model = DeepOKHS.load(folder/'fit'/'model.pt')
    with np.load(folder/'norm.npz') as z:
        mu,std = z['mu'],z['std']
    init = (np.load(DATA/'input'/'lorenz_41.npz')['id'][:,0]-mu)/std
    index = sum((i+1)*ord(c) for i,c in enumerate(case))
    eps = paired(np.random.default_rng([9203,index,0,seed]),init.shape)
    t = STEP*np.arange(1,40)
    def evaluate(x):
        a,cost = contributions(model,x,t)
        mask = options(cost,2)
        # Explicitly score all candidate omissions rather than use Gram matrices.
        residual = np.einsum('mi,bitd->bmtd',1-mask,a,optimize=True)
        scores = (residual**2).mean((2,3))
        labels = np.argmin(scores,axis=1)
        return labels,a,mask,scores
    labels = evaluate(init)[0]
    noisy = init+eps*.0001
    changed = np.stack([evaluate(v)[0] for v in noisy])!=labels
    draw,i = np.argwhere(changed)[0]
    lo,hi = init[i],noisy[draw,i]
    rows = []
    def rms(a):
        return 100*np.sqrt((a*a).mean())
    for j in range(23):
        ids,a,mask,scores = evaluate(np.stack([lo,hi]))
        assert ids[0]!=ids[1]
        pred = np.einsum('bi,bitd->btd',mask[ids],a)
        fixed = np.einsum('i,bitd->btd',mask[ids[0]],a)
        rows.append(dict(step=j,start=i,draw=draw,input_pct=rms(hi-lo),left=ids[0],right=ids[1],
                         adaptive=rms(pred[1]-pred[0]),fixed=rms(fixed[1]-fixed[0]),
                         full=rms(a[1].sum(0)-a[0].sum(0)),
                         left_margin=scores[0,ids[1]]-scores[0,ids[0]],
                         right_margin=scores[1,ids[0]]-scores[1,ids[1]]))
        mid = (lo+hi)/2
        if evaluate(mid[None])[0][0]==ids[0]:
            lo = mid
        else:
            hi = mid
    write(root/'boundary.csv',rows)


if __name__=='__main__':
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    run(p.parse_args().root)
