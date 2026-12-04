"""Forecast on the saved time grid given a saved selector and a physical x0."""
import argparse
from pathlib import Path

import numpy as np
import torch
from calibrate import source, raw_features
from run import Model
from modal_pool import ADDED, ROOT
from individual_modes import IndividualForecast, polynomial_fit, radial_fit


def physical_encoder(case, seed, x_train, z_train):
    if case == 'cubic_sensor':
        # Inverse of the fixed invertible cubic shear followed by rotation is cubic.
        # Historical known dictionary values only; inference sees the rotated sensor x0.
        return polynomial_fit(x_train, z_train, 3)
    if case in ADDED:
        return lambda initial: initial
    net = Model(x_train.shape[1], 6, 24).double().eval()
    net.load_state_dict(torch.load(source(case,seed)/'best.pt', weights_only=True))
    with np.load(ROOT/'results'/'calibration'/case/f'seed-{seed}'/'calibration.npz') as data:
        spec = dict(data)
    spec['degree'] = int(spec['degree'])
    def encode(initial):
        with torch.no_grad():
            return raw_features(initial, net, spec) @ spec['basis']
    return encode


def save_model(path, model, case, seed, times, initial, target, training_features):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(case=case, seed=seed, times=times, eig=model.eig, vectors=model.vectors,
                 flow=model.flow, full_readout=model.full_readout, common=model.common,
                 readouts=np.stack(model.readouts), rule=model.rule, physical_dim=initial.shape[1],
                 pairs=np.array([list(p) if len(p)==2 else [p[0],-1] for p in model.pairs]))
    if case == 'cubic_sensor':
        state.update(encoder_inputs=initial, encoder_outputs=training_features)
    if model.rule not in ('modal','fixed'):
        state.update(guide_inputs=initial, guide_outputs=target)
    np.savez_compressed(path, **state)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        state = dict(data)
    case = str(state['case'])
    dimension = int(state['physical_dim'])
    encode = physical_encoder(case, int(state['seed']), state.get('encoder_inputs',np.empty((0,dimension))),
                              state.get('encoder_outputs'))
    pairs = [tuple(int(i) for i in row if i >= 0) for row in state['pairs']]
    model = IndividualForecast(encode, state['eig'], state['vectors'], state['flow'], pairs,
                               state['readouts'], int(state['common']), state['full_readout'])
    model.physical_dim = dimension
    model.rule = str(state['rule'])
    if model.rule.startswith('poly'):
        model.teachers[model.rule] = polynomial_fit(state['guide_inputs'], state['guide_outputs'],
                                                   int(model.rule[4:]))
    elif model.rule == 'radial':
        model.teachers[model.rule] = radial_fit(state['guide_inputs'], state['guide_outputs'])
    return model, state['times'], dimension


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('x0', nargs='+', type=float)
    args = p.parse_args()
    model, times, dimension = load_model(args.model)
    if len(args.x0) != dimension or not np.isfinite(args.x0).all():
        p.error(f'Expected {dimension} finite physical coordinates')
    pairs, values = model.forecast(args.x0)
    print('mode indices:', pairs[0], 'eigenvalues:', model.eig[list(pairs[0])])
    print('time', *['y'+str(i) for i in range(values.shape[-1])], sep=',')
    for t, row in zip(times, values[0]):
        print(t, *row, sep=',')
