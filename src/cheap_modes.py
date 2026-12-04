"""Block selection for real rank two; inputs are row-wise eigen-coordinates."""
import numpy as np


def blocks(eig):
    return [(i,) for i in range(len(eig)) if eig[i].imag >= 0]


def block_matrix(z,i,eig):
    a=z[...,i]
    return (a.real[...,None] if eig[i].imag==0
            else np.stack([a.real,a.imag],axis=-1))


def design(z,ids,eig):
    return np.concatenate([block_matrix(z,i,eig) for i in ids],axis=-1)


def decoder(design,y):
    x=design.reshape(-1,design.shape[-1])
    scales=np.maximum(np.linalg.norm(x,axis=0),1e-30)
    return np.linalg.lstsq(x/scales,y.reshape(len(x),-1),rcond=1e-10)[0]/scales[:,None]


def sparse_window(z0,flow,labels):
    # Midpoint per equal-count bin, including the difference in bin lengths.
    bins=np.array_split(np.arange(len(flow)),min(len(flow),3))
    idx=[b[len(b)//2] for b in bins]
    w=np.sqrt([len(b)/len(flow) for b in bins])[None,:,None]
    return (z0[:,None]*flow[idx])*w,labels*w


def window_indices(n):
    return [b[len(b)//2] for b in np.array_split(np.arange(n),min(n,3))]


def greedy(eig,z,y,starts=1):
    """Squared output alignment after residualizing the second block."""
    y=y.reshape(-1,y.shape[-1])
    bases={}
    align={}
    for (i,) in blocks(eig):
        x=block_matrix(z,i,eig).reshape(len(y),-1)
        u,s,_=np.linalg.svd(x,full_matrices=False)
        if s[0]==0 or s[-1]<=s[0]*1e-10:
            continue
        bases[i]=u
        align[i]=u.T@y
    real=sorted((i for i in bases if eig[i].imag==0),
                key=lambda i:np.sum(align[i]**2),reverse=True)
    scores={(i,):np.sum(align[i]**2) for i in bases if eig[i].imag!=0}
    for i in real[:starts]:
        for j in real:
            if i==j: continue
            corr=(bases[i].T@bases[j]).item()
            remaining=1-corr*corr
            if remaining<=1e-12: continue
            incremental=align[j]-corr*align[i]
            scores[tuple(sorted((i,j)))]=np.sum(align[i]**2)+np.sum(incremental**2)/remaining
    if not scores:
        raise ValueError('No independent real rank-two candidate')
    return max(scores,key=scores.get)


def prefix_energy(eig,z0,measured_prefix,prefix_flow,observed_prefix,far_flow):
    """No measured horizon outputs. Joint short-window readout, additive block proxy."""
    ix = [i for (i,) in blocks(eig)]
    c=decoder(design(measured_prefix,ix,eig),observed_prefix)
    cursor=0
    scores={}
    for i in ix:
        dim = 1 if eig[i].imag == 0 else 2
        coeff=c[cursor:cursor+dim]
        cursor+=dim
        propagated=z0[:,i,None]*prefix_flow[None,:,i]
        error=np.mean(abs(propagated-measured_prefix[...,i])**2)
        reliability=1/(1+error/max(np.mean(abs(measured_prefix[...,i])**2),1e-30))
        future=z0[:,i,None]*far_flow[None,:,i]
        columns=future.real[...,None] if dim==1 else np.stack([future.real,future.imag],axis=-1)
        scores[i]=np.mean(np.sum((columns@coeff)**2,axis=-1))*reliability
    real=sorted((i for i in ix if eig[i].imag==0),key=scores.get,reverse=True)
    options={(i,):scores[i] for i in ix if eig[i].imag!=0}
    if len(real)>=2:
        options[tuple(sorted(real[:2]))]=sum(scores[i] for i in real[:2])
    return max(options,key=options.get)


def pair_moments(eig,z,y):
    """Best two real columns or one complex block using one correlation matrix."""
    y=y.reshape(-1,y.shape[-1])
    real=np.flatnonzero(eig.imag==0)
    best_score=-np.inf
    best=None
    if len(real)>=2:
        x=z[...,real].real.reshape(len(y),len(real))
        scale=np.linalg.norm(x,axis=0)
        x=x/np.where(scale>0,scale,1.)
        g=x.T@x
        b=x.T@y
        i,j=np.triu_indices(len(real),1)
        rho=g[i,j]
        det=1-rho*rho
        valid=(scale[i]>0)&(scale[j]>0)&(det>1e-12)
        # Incremental alignment of j after projecting away i.
        if np.any(valid):
            i,j,rho,det=i[valid],j[valid],rho[valid],det[valid]
            scores=np.sum(b[i]**2,axis=1)+np.sum((b[j]-rho[:,None]*b[i])**2,axis=1)/det
            k=np.argmax(scores)
            best_score=scores[k]
            best=(real[i[k]],real[j[k]])
    for i in np.flatnonzero(eig.imag>0):
        block=block_matrix(z,i,eig).reshape(len(y),2)
        u,s,_=np.linalg.svd(block,full_matrices=False)
        if len(s) < 2 or s[-1] <= s[0]*1e-10:
            continue
        score=np.sum((u.T@y)**2)
        if score>best_score:
            best_score,best=score,(i,)
    if best is None:
        raise ValueError('No independent real rank-two candidate')
    return best


def representative_times(flow):
    """Return one midpoint/weight per bin; subdivide when modal laws vary quickly."""
    flow=np.asarray(flow)
    if flow.ndim != 2 or 0 in flow.shape or not np.isfinite(flow).all():
        raise ValueError('Expected finite time-by-mode factors')
    mag=np.abs(flow)
    # Clip tiny tails relative to each mode's own maximum on this horizon.
    logmag=np.log(np.maximum(mag,np.maximum(mag.max(axis=0)*1e-12,1e-300)))
    phase=np.unwrap(np.angle(flow),axis=0)
    n=min(3,len(flow))
    while True:
        bins=np.array_split(np.arange(len(flow)),n)
        if all(np.ptp(phase[b],axis=0).max()<=np.pi/2 and
               np.ptp(logmag[b],axis=0).max()<=np.log(2) for b in bins):
            return np.array([b[len(b)//2] for b in bins]),np.array([len(b)/len(flow) for b in bins])
        n=min(len(flow),2*n)


def select_sampled_pair(eig,z0,sampled_flow,sampled_targets,weights):
    """Fit from sampled historical outputs only. No held-out targets accepted."""
    eig, z0, sampled_flow, sampled_targets, weights = map(
        np.asarray, (eig, z0, sampled_flow, sampled_targets, weights)
    )
    if (eig.ndim != 1 or sampled_flow.ndim != 2 or z0.ndim != 2
            or sampled_targets.ndim != 3 or 0 in sampled_targets.shape
            or sampled_targets.shape[:2] != (len(z0), len(sampled_flow))
            or weights.shape != (len(sampled_flow),)
            or sampled_flow.shape[1] != len(eig) or z0.shape[1] != len(eig)
            or not np.isrealobj(sampled_targets) or not np.isrealobj(weights)
            or not all(np.isfinite(a).all() for a in
                       (eig, z0, sampled_flow, sampled_targets, weights))
            or not np.all(weights > 0)):
        raise ValueError('Expected aligned finite modal data, real outputs and positive weights')
    root_weight = np.sqrt(weights)[None, :, None]
    features = z0[:, None] * sampled_flow * root_weight
    targets = sampled_targets * root_weight
    ids = pair_moments(eig, features, targets)
    return ids, decoder(design(features, ids, eig), targets)


def independent_real_scores(initial_second_moments, flow, readout, weights=None):
    """Expected output energy by real mode with diagonal initial second moments.

    Readout has one row per mode. The specified weights define the time objective.
    """
    moments, flow, readout = map(np.asarray, (initial_second_moments, flow, readout))
    if (flow.ndim != 2 or 0 in flow.shape or moments.shape != (flow.shape[1],)
            or readout.ndim != 2 or readout.shape[0] != len(moments)
            or any(not np.isrealobj(a) or not np.isfinite(a).all()
                   for a in (moments, flow, readout)) or np.any(moments < 0)):
        raise ValueError('Expected finite real flows, readout rows and nonnegative second moments')
    if weights is not None:
        weights = np.asarray(weights)
        if (weights.shape != (len(flow),) or not np.isfinite(weights).all()
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError('Expected nonnegative time weights with positive sum')
    return moments * np.sum(readout**2, axis=1) * np.average(flow**2, axis=0, weights=weights)
