"""Select a fixed real rank-two forecast space separately for each initial state."""
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from scipy.interpolate import RBFInterpolator
from cheap_modes import decoder, design
from select_space import candidate_scores
from modal_pool import factors


def powers(dimension, degree):
    return [indices for k in range(degree + 1)
            for indices in combinations_with_replacement(range(dimension), k)]


def polynomial_inputs(x, terms):
    return np.column_stack([np.prod(x[:, ids], axis=1) if ids else np.ones(len(x))
                            for ids in terms])


def polynomial_fit(x, y, degree):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-12)
    terms = powers(x.shape[1], degree)
    basis = polynomial_inputs((x-center)/scale, terms)
    coeff = np.linalg.lstsq(basis, y.reshape(len(x), -1), rcond=1e-10)[0]
    def evaluate(initial):
        basis = polynomial_inputs((initial-center)/scale, terms)
        return (basis @ coeff).reshape((len(initial),) + y.shape[1:])
    return evaluate


def radial_fit(initial, target):
    center = initial.mean(axis=0)
    scale = np.maximum(initial.std(axis=0), 1e-12)
    # Positive smoothing tolerates repeated states. Degree zero also permits
    # inputs supported on a lower-dimensional subset of the sensor space.
    radial = RBFInterpolator((initial-center)/scale, target.reshape(len(initial), -1),
                             kernel='gaussian', epsilon=.8, smoothing=1e-8, degree=0)
    def interpolate(x):
        return radial((x-center)/scale).reshape((len(x),) + target.shape[1:])
    return interpolate


def checked_history(initial, target, ntime, physical_dim=None, outputs=None):
    initial, target = np.asarray(initial), np.asarray(target)
    if (initial.ndim != 2 or 0 in initial.shape or target.ndim != 3
            or target.shape[:2] != (len(initial), ntime) or not target.shape[2]
            or (physical_dim is not None and initial.shape[1] != physical_dim)
            or (outputs is not None and target.shape[2] != outputs)
            or not all(np.isrealobj(a) and np.isfinite(a).all() for a in (initial, target))):
        raise ValueError('Expected aligned finite real states and trajectory/time/output targets')
    return initial, target


def errors(predictions, outputs):
    """Per-trajectory MSE per candidate; predictions are (batch, pair, time, output)."""
    if predictions.ndim != 4 or outputs.shape != (len(predictions), *predictions.shape[2:]):
        raise ValueError('Predictions and targets must match in trajectory, time and output dimensions')
    return np.mean((predictions-outputs[:, None])**2, axis=(2, 3))


class IndividualForecast:
    """Model for one generator and target horizon. Inference accepts physical x0 only."""

    def __init__(self, encode, eig, vectors, flow, pairs, readouts, common, full_readout):
        self.encode = encode
        self.eig, self.vectors, self.flow = eig, vectors, flow
        self.pairs, self.readouts, self.common = pairs, readouts, common
        self.all_ids = tuple(np.flatnonzero(eig.imag >= 0))
        self.full_readout = full_readout
        self.physical_dim = None
        self.rule = 'modal'
        self.teachers = {}

    @classmethod
    def from_history(cls, matrix, q, times, encode, initial, target):
        times = np.asarray(times)
        if (not 0 < q <= 1 or times.ndim != 1 or not times.size
                or not np.isfinite(times).all() or np.any(times < 0)):
            raise ValueError('Expected a finite nonnegative time grid and 0 < q <= 1')
        initial, target = checked_history(initial, target, len(times))
        if len(initial) < 4:
            raise ValueError('Four-fold selection requires at least four historical trajectories')
        eig, vectors = np.linalg.eig(matrix)
        flow = factors(times, eig, q)
        features = encode(initial)
        records, _ = candidate_scores(eig, vectors, features[:, None], flow,
                                      (target[:, :1], target), 1.)
        pairs = [r['ids'] for r in records]
        readouts = [r['c'] for r in records]
        common = int(np.argmin([r['cv'] for r in records]))
        propagated = (features @ vectors)[:, None] * flow
        full_readout = decoder(design(propagated, np.flatnonzero(eig.imag >= 0), eig), target)
        model = cls(encode, eig, vectors, flow, pairs, readouts, common, full_readout)
        model.physical_dim = initial.shape[1]
        return model

    def candidates(self, initial):
        propagated = (self.encode(initial) @ self.vectors)[:, None] * self.flow
        predictions = np.stack([design(propagated, ids, self.eig) @ c
                                for ids, c in zip(self.pairs, self.readouts)], axis=1)
        full = design(propagated, self.all_ids, self.eig) @ self.full_readout
        return predictions, full

    def indices(self, name, initial, predictions, full):
        if name == 'fixed':
            return np.full(len(initial), self.common)
        teacher = full if name == 'modal' else self.teachers[name](initial)
        return np.argmin(errors(predictions, teacher), axis=1)

    def tune(self, initial, target, validation_initial, validation_target):
        """Choose the guide trajectory by validation MSE of the selected pair."""
        ntime, outputs = len(self.flow), self.full_readout.shape[1]
        initial, target = checked_history(initial, target, ntime, self.physical_dim, outputs)
        validation_initial, validation_target = checked_history(
            validation_initial, validation_target, ntime, self.physical_dim, outputs)
        teachers = {}
        for degree in (2, 3, 5):
            if comb(initial.shape[1] + degree, degree) <= 3*len(initial)//4:
                teachers[f'poly{degree}'] = polynomial_fit(initial, target, degree)
        teachers['radial'] = radial_fit(initial, target)
        predictions, full = self.candidates(validation_initial)
        losses = errors(predictions, validation_target)
        rows = np.arange(len(losses))
        risk = {}
        for rule in ('modal', 'fixed', *teachers):
            if rule in teachers:
                selected = np.argmin(errors(predictions, teachers[rule](validation_initial)), axis=1)
            else:
                selected = self.indices(rule, validation_initial, predictions, full)
            risk[rule] = losses[rows, selected].mean()
        # Near ties favour the full modal law, then the globally fixed pair.
        margin = .002 * risk['fixed']
        self.rule = next(rule for rule in risk if risk[rule] <= min(risk.values())+margin)
        self.teachers = teachers
        return risk

    def forecast(self, initial):
        initial = np.atleast_2d(np.asarray(initial, dtype=float))
        if (initial.ndim != 2 or 0 in initial.shape or not np.isfinite(initial).all()
                or (self.physical_dim is not None and initial.shape[1] != self.physical_dim)):
            raise ValueError('Expected a finite physical initial state or a batch of them')
        predictions, full = self.candidates(initial)
        selected = self.indices(self.rule, initial, predictions, full)
        return [self.pairs[i] for i in selected], predictions[np.arange(len(initial)), selected]
