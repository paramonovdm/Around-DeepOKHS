"""End-to-end fine-tuning of a calibrated Deep OKHS model (row convention)."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from pymittagleffler import mittag_leffler

from calibrate import Q, ROOT, raw_features, source
from dynamics import CASES
from operators import quadrature
from run import Model


class FractionalFlow(torch.autograd.Function):
    """First derivative of E_q(t^q A) via divided differences for a real generator."""

    @staticmethod
    def forward(ctx, matrix, times, q):
        eig, vectors = np.linalg.eig(matrix.detach().numpy())
        if np.linalg.matrix_rank(vectors) != len(eig):
            raise ArithmeticError('A complete eigenbasis is required')
        inverse = np.linalg.inv(vectors)
        powers = times.numpy()[:, None] ** q
        values = mittag_leffler(powers * eig, q, 1)
        flow = (vectors * values[:, None, :]) @ inverse
        if not np.isfinite(flow).all() or np.max(abs(flow.imag)) > 1e-6*max(1.,np.max(abs(flow))):
            raise ArithmeticError('Unstable fractional flow')
        ctx.spectral = (eig, vectors, inverse, powers, values, q)
        return torch.from_numpy(flow.real.copy())

    @staticmethod
    def backward(ctx, grad):
        eig, vectors, inverse, powers, values, q = ctx.spectral
        diff = eig[:, None] - eig[None, :]
        close = abs(diff) < 1e-7 * (1 + abs(eig[:, None]) + abs(eig[None, :]))
        divided = (values[:, :, None] - values[:, None, :]) / np.where(close, 1., diff)
        # d E_q(z)/dz = E_{q,q}(z)/q. A midpoint also handles nearly equal roots.
        i, j = np.where(close)
        mid = (eig[i] + eig[j])/2
        divided[:, i, j] = powers * mittag_leffler(powers*mid, q, q) / q
        adjoint = vectors.T @ grad.numpy() @ inverse.T
        derivative = inverse.T @ (adjoint*divided).sum(axis=0) @ vectors.T
        return torch.from_numpy(derivative.real.copy()), None, None


def flow(matrix, times, q=Q):
    if q == 1:
        return torch.matrix_exp(times[:,None,None]*matrix)
    return FractionalFlow.apply(matrix, times, q)


def calibrated_model(case, seed):
    path = source(case, seed)
    dim = len(CASES[case][2])
    net = Model(dim, 6, 24).double()
    net.load_state_dict(torch.load(path/'best.pt', map_location='cpu', weights_only=True))
    root = ROOT/'results'/'calibration'
    sub = Path(case)/f'seed-{seed}'
    with np.load(root/sub/'calibration.npz') as data:
        spec = dict(data)
        spec['degree'] = int(spec['degree'])
    with np.load(root/'forecast-aware-final'/sub/'params.npz') as data:
        params = dict(data)
    return JointModel(net, spec, params)


class JointModel(nn.Module):
    """Keep the calibrated basis and update the neural encoder inside it."""

    def __init__(self, net, spec, params, q=Q):
        super().__init__()
        self.q = q
        self.spec = spec
        self.net = net.requires_grad_(False)
        self.register_buffer('basis', torch.from_numpy(spec['basis']))
        self.anchor = float(params['anchor'])
        # Optimise weight increments in units that compensate for large whitening gains.
        self.encoder_scale = max(1., np.linalg.norm(spec['basis'][-6:], 2))
        self.shifts = nn.ParameterList([nn.Parameter(torch.zeros_like(p))
                                        for p in net.encoder.parameters()])
        self.matrix = nn.Parameter(torch.tensor(spec['matrix']))
        self.decoder = nn.Parameter(torch.tensor(spec['readout']))
        self.initial_map = nn.Parameter(torch.tensor(params['initial_map']))
        self.readout = nn.Parameter(torch.tensor(params['readout']))

    def polynomials(self, x):
        return torch.from_numpy(raw_features(x.numpy(), self.net, self.spec)[..., :-6])

    def encode(self, x, fixed=None):
        if fixed is None:
            fixed = self.polynomials(x)
        weights = {name: p + delta/self.encoder_scale
                   for (name,p),delta in zip(self.net.encoder.named_parameters(), self.shifts)}
        neural = torch.func.functional_call(self.net.encoder, weights, x)
        return torch.cat((fixed, neural), dim=-1) @ self.basis

    def predict(self, observed, times):
        if (observed.ndim != 3 or observed.shape[2] != self.readout.shape[1]
                or times.ndim != 1 or not 0 < observed.shape[1] <= len(times)
                or times[0] != 0 or not torch.all(torch.diff(times) > 0)
                or not torch.isfinite(observed).all() or not torch.isfinite(times).all()):
            raise ValueError('Expected a finite prefix and increasing times from zero')
        transfer = flow(self.matrix, times, self.q) @ self.readout
        prior = self.encode(observed[:,0]) @ self.initial_map
        design = transfer[:observed.shape[1]].transpose(1,2).reshape(-1,len(self.matrix))
        residual = observed.flatten(1) - prior @ design.T
        penalty = self.anchor * torch.linalg.matrix_norm(design, 2).square().clamp_min(1.)
        normal = design.T @ design + penalty * torch.eye(len(self.matrix),dtype=design.dtype)
        amp = prior + torch.linalg.solve(normal, design.T @ residual.T).T
        return torch.einsum('bi,tij->btj',amp,transfer)


class TrainingBatch:
    def __init__(self, x, times, cut, model):
        self.x = torch.from_numpy(x)
        self.times = torch.from_numpy(times)
        self.n = int(np.sum(times <= cut+1e-12))
        ends = np.linspace(1,len(times)-1,16).round().astype(int)
        self.target = self.x[:,ends]
        self.nodes, self.weights = quadrature(x,times,times[ends],getattr(model,'q',Q),12,'cpu')

        self.fixed_nodes = model.polynomials(self.nodes)
        self.fixed_target = model.polynomials(self.target)

    def losses(self, model, variant):
        forecast = self.x.new_zeros(())
        if variant == 'initial':
            prior = model.encode(self.x[:,0]) @ model.initial_map
            transfer = flow(model.matrix, self.times[self.n:],getattr(model,'q',Q)) @ model.readout
            prediction = torch.einsum('bi,tij->btj',prior,transfer)
            forecast = (prediction-self.x[:,self.n:]).square().mean()
        elif variant != 'closure':
            prediction = model.predict(self.x[:,:self.n],self.times)
            forecast = (prediction[:,self.n:] - self.x[:,self.n:]).square().mean()
        if variant == 'maps':
            return torch.stack((forecast,forecast.new_zeros(()),forecast.new_zeros(())))
        z = model.encode(self.target, self.fixed_target)
        integrated = torch.einsum('beqk,eq->bek', model.encode(self.nodes, self.fixed_nodes), self.weights)
        residual = z - model.encode(self.x[:,:1]) - integrated @ model.matrix
        reconstruction = z @ model.decoder - self.target
        return torch.stack((forecast, residual.square().mean(), reconstruction.square().mean()))


@torch.no_grad()
def predict_joint(case, seed, observed, times, checkpoint):
    model = calibrated_model(case,seed)
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model.load_state_dict(state)
    return model.predict(torch.as_tensor(observed,dtype=torch.float64),
                         torch.as_tensor(times,dtype=torch.float64)).numpy()
