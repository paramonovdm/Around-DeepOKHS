"""Synthetic trajectories for Caputo initial value problems, 0 < q < 1."""
import numpy as np
from scipy.special import gamma
from pymittagleffler import mittag_leffler

CASES = {
    "linear": (5., 1., [0.25], [1.25]),
    "logistic": (3., 1., [0.04], [0.45]),
    "lotka": (5., 2., [0.6, 0.4], [2.4, 1.8]),
}
PAPER = {"linear": [0.74246, 9.3567e-8, 7.6991e-8],
         "logistic": [3.2412, 1.3120e-3, 2.9422e-5],
         "lotka": [4.1836, 9.0993e-3, 7.9413e-4]}


def field(name, x):
    if name == "logistic":
        return 1.5 * x * (1 - x)
    u, v = x.T
    return np.stack([1.5*u - u*v, u*v - 1.2*v], axis=-1)


def trajectories(name, initial, times, q, refine):
    if name == "linear":
        response = mittag_leffler(-2 * times**q, q, 1).real
        return initial[:, None, :] * response[None, :, None]
    # Fractional Adams predictor-corrector in product-integration form.
    steps = (len(times)-1)*refine
    h = times[-1]/steps
    index = np.arange(steps+2, dtype=float)
    predictor = np.diff(index**q)
    corrector = np.diff(index**(q+1), n=2)
    history = np.empty((steps+1, *initial.shape))
    values = np.empty_like(history)
    values[0] = initial
    history[0] = field(name, initial)
    for n in range(steps):
        pred = initial + h**q/gamma(q+1) * np.einsum(
            'j,jbd->bd', predictor[n::-1], history[:n+1])
        first = n**(q+1) - (n-q)*(n+1)**q
        integral = first * history[0] + field(name, pred)
        if n:
            integral += np.einsum('j,jbd->bd', corrector[n-1::-1], history[1:n+1])
        values[n+1] = initial + h**q/gamma(q+2)*integral
        history[n+1] = field(name, values[n+1])
    return values[::refine].transpose(1, 0, 2)
