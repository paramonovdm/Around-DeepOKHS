"""Quadratures, trajectory kernels and linear modal forecasts (row coordinates)."""
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.special import roots_jacobi, gamma
from pymittagleffler import mittag_leffler


def quadrature(x, t, ends, q, order, device):
    nodes, weights = roots_jacobi(order, q-1, 0)
    points = ends[:, None]*(1+nodes)/2
    states = CubicSpline(t, x, axis=1)(points)
    weights = (ends[:, None]/2)**q * weights/gamma(q)
    return (torch.as_tensor(states, device=device), torch.as_tensor(weights, device=device))


def gram(block, count, device, size=12):
    out = torch.empty((count, count), device=device, dtype=torch.float64)
    for i in range(0, count, size):
        a = slice(i, min(i+size, count))
        for j in range(i, count, size):
            b = slice(j, min(j+size, count))
            value = block(a, b)
            out[a, b] = value
            if j != i:
                out[b, a] = value.T
    return out


def whitening(g):
    vals, vec = torch.linalg.eigh((g+g.T)/2)
    keep = vals > vals[-1]*1e-8
    return vec[:, keep] / vals[keep].sqrt()


def rbf(x, y, bandwidth):
    return torch.exp(-0.5*(torch.cdist(x, y)/bandwidth).square())


def fixed_models(x, validation, t, prefix, q, order, device, bandwidth_scale=1.):
    states = torch.as_tensor(x, device=device)
    flat = states.flatten(0, 1)
    centers = flat[torch.linspace(0, len(flat)-1, min(96,len(flat)), device=device).long()]
    bandwidth = torch.pdist(centers).median().clamp_min(1e-3)
    bandwidth = bandwidth * bandwidth_scale
    nodes, weights = quadrature(x, t, t[-1:], q, order, device)
    nodes, w = nodes[:, 0], weights[0]

    def kernel_block(a, b):
        k = rbf(nodes[a].flatten(0,1), nodes[b].flatten(0,1), bandwidth)
        return torch.einsum('ipjr,p,r->ij', k.reshape(len(nodes[a]),order,len(nodes[b]),order),w,w)

    g = gram(kernel_block, len(x), device)

    def raw_occupation(y):
        shape = y.shape[:-1]
        parts = []
        for chunk in y.reshape(-1,y.shape[-1]).split(256):
            k = rbf(chunk, nodes.flatten(0,1), bandwidth)
            parts.append(k.reshape(len(chunk), len(nodes), order) @ w)
        return torch.cat(parts).reshape(*shape,-1)

    raw = raw_occupation(states)
    valid0 = raw_occupation(torch.as_tensor(validation[:,0],device=device))
    vals, vecs = torch.linalg.eigh((g+g.T)/2)
    candidates = []
    best = float('inf')
    for rank in range(1, int((vals > vals[-1]*1e-8).sum())+1):
        basis = vecs[:,-rank:] / vals[-rank:].sqrt()
        z = raw @ basis
        integrated = g @ basis
        generator = torch.linalg.lstsq(integrated, z[:,-1]-z[:,0]).solution.cpu().numpy()
        linear = read(z.cpu().numpy(), x)
        with np.errstate(over='ignore',invalid='ignore'):
            try:
                pred = forecast(generator,linear,(valid0 @ basis).cpu().numpy(),
                                validation[:,prefix],t,prefix,q)
                score = float(np.mean((pred[:,~prefix]-validation[:,~prefix])**2))
            except (ArithmeticError,np.linalg.LinAlgError):
                score = float('inf')
        candidates.append(score if np.isfinite(score) else None)
        if score < best:
            best, selected = score, (generator,linear,basis)
    if not np.isfinite(best):
        raise ArithmeticError('No finite OKHS validation forecast')
    generator,linear,basis = selected
    okhs = (generator,linear,lambda y: raw_occupation(y) @ basis)
    diagnostic = dict(selected_rank=basis.shape[1],validation_mse_by_rank=candidates)

    basis_d = whitening(rbf(centers, centers, bandwidth))
    def snapshots(y):
        return (rbf(y.reshape(-1,y.shape[-1]), centers, bandwidth) @ basis_d).reshape(*y.shape[:-1],-1)
    d = snapshots(states).cpu().numpy()
    transition = np.linalg.lstsq(d[:,:-1].reshape(-1,d.shape[-1]),
                                 d[:,1:].reshape(-1,d.shape[-1]),rcond=1e-8)[0]
    return okhs, (transition,read(d,x),snapshots), diagnostic


def read(z, x):
    return np.linalg.lstsq(z.reshape(-1,z.shape[-1]), x.reshape(-1,x.shape[-1]), rcond=1e-8)[0]


def modal_transfer(matrix, readout, time, q):
    """Propagate columns without silently inverting a deficient eigenbasis."""
    vals, vec = np.linalg.eig(matrix)
    if np.linalg.matrix_rank(vec) < len(vals):
        if q == 1:
            return np.stack([expm(t * matrix) @ readout for t in time])
        raise ArithmeticError("Fractional modal forecast requires a complete eigenbasis")
    factor = mittag_leffler(time[:,None]**q*vals[None,:],q,1)
    transfer = np.einsum('ij,tj,jk->tik',vec,factor,np.linalg.solve(vec,readout))
    if not np.isfinite(transfer).all():
        raise ArithmeticError("Nonfinite modal forecast")
    if np.max(np.abs(transfer.imag)) > 1e-5*max(1,np.abs(transfer).max()):
        raise ArithmeticError("Complex modal reconstruction failed")
    return transfer.real


def forecast(matrix, readout, initial_features, observed, time, prefix, q, discrete=False):
    # Columns of transfer[t] map initial row features to physical outputs.
    # Fit initial feature coefficients to the entire available prefix, with
    # Tikhonov anchoring at the measured encoded initial condition.
    if discrete:
        transfer = [readout]
        for _ in time[1:]:
            transfer.append(matrix @ transfer[-1])
        transfer = np.stack(transfer)
    else:
        transfer = modal_transfer(matrix,readout,time,q)
    design = transfer[prefix].transpose(0,2,1).reshape(-1,len(matrix))
    residual = observed.reshape(len(observed),-1) - initial_features @ design.T
    ridge = 1e-6 * max(np.linalg.norm(design,2)**2,1.)
    correction = np.linalg.solve(design.T@design + ridge*np.eye(len(matrix)), design.T@residual.T)
    return np.einsum('bi,tij->btj', initial_features+correction.T, transfer)
