"""Synthetic trajectories for Caputo initial value problems, 0 < q < 1."""
import numpy as np
from scipy.special import gamma
from pymittagleffler import mittag_leffler

CASES = {
    "linear": (5., 1., [0.25], [1.25]),
    "logistic": (3., 1., [0.04], [0.45]),
    "quadratic": (3., 1., [0.10], [1.40]),
    "lotka": (5., 2., [0.6, 0.4], [2.4, 1.8]),
    "pendulum": (5., 2., [-2., -1.], [2., 1.]),
    "van_der_pol": (5., 2., [-2., -1.5], [2., 1.5]),
    "stuart_landau": (7., 4., [-1.5, -1.5], [1.5, 1.5]),
}
PAPER = {"linear": [0.74246, 9.3567e-8, 7.6991e-8],
         "logistic": [3.2412, 1.3120e-3, 2.9422e-5],
         "quadratic": [1.8051, 2.5739e-5, 4.0301e-6],
         "lotka": [4.1836, 9.0993e-3, 7.9413e-4],
         "pendulum": [11.897, 1.3266, 0.63557],
         "van_der_pol": [10.501, 37.576, 27.108],
         "stuart_landau": [3.2608, 21.441, 2.8504]}


def field(name, x):
    if name == "logistic":
        return 1.5 * x * (1 - x)
    if name == "quadratic":
        return x - 0.5 * x**2
    u, v = x.T
    if name == "lotka":
        return np.stack([1.5*u - u*v, u*v - 1.2*v], axis=-1)
    if name == "pendulum":
        return np.stack([v, -np.sin(u)], axis=-1)
    if name == "van_der_pol":
        return np.stack([v, (1 - u**2) * v - u], axis=-1)
    if name == "stuart_landau":
        growth = 1 - (u**2 + v**2)
        return np.stack([growth * u - v, growth * v + u], axis=-1)
    raise ValueError(f"Unknown nonlinear system: {name}")


def trajectories(name, initial, times, q, refine):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or times.size < 2 or not np.isfinite(times).all()
            or times[0] != 0 or not np.all(np.diff(times) > 0)):
        raise ValueError("Expected increasing times starting at zero")
    if not 0 < q <= 1:
        raise ValueError("Expected 0 < q <= 1")
    if name == "linear":
        response = mittag_leffler(-2 * times**q, q, 1).real
        return initial[:, None, :] * response[None, :, None]
    if not isinstance(refine, (int, np.integer)) or refine < 1:
        raise ValueError("refine must be a positive integer")
    if not np.allclose(np.diff(times), times[-1] / (len(times)-1), rtol=1e-9, atol=0):
        raise ValueError("Fractional Adams solver requires a uniform observation grid")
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
