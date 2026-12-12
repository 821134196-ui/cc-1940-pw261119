"""Numerically robust Bernoulli function and its derivative.

B(x) = x / (exp(x) - 1) arises from the Scharfetter–Gummel discretisation of
the drift term.  It is evaluated from series near x = 0 and from a stable
exponential form elsewhere; the two branches agree to ~1e-16, so the result is
smooth for Newton linearisation.
"""

import numpy as np

_OVERFLOW = 700.0


def bernoulli(x):
    """B(x) = x / (exp(x) - 1), vectorised, overflow-safe."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-4
    xs = x[small]
    out[small] = 1.0 - xs / 2.0 + xs**2 / 12.0 - xs**4 / 720.0
    big = ~small
    xb = x[big]
    clipped = np.clip(xb, -_OVERFLOW, _OVERFLOW)
    val = clipped / np.expm1(clipped)
    # Above exp(700) the function underflows to 0; below -700 it is -x.
    val = np.where(xb > _OVERFLOW, 0.0, val)
    val = np.where(xb < -_OVERFLOW, -xb, val)
    out[big] = val
    return out


def bernoulli_deriv(x):
    """dB/dx for B(x) = x / (exp(x) - 1)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    xs = x[small]
    out[small] = -0.5 + xs / 6.0 - xs**3 / 180.0
    big = ~small
    xb = x[big]
    clipped = np.clip(xb, -_OVERFLOW, _OVERFLOW)
    e = np.exp(clipped)
    em1 = np.expm1(clipped)
    val = (e - 1.0 - clipped * e) / (em1 * em1)
    val = np.where(xb > _OVERFLOW, 0.0, val)
    val = np.where(xb < -_OVERFLOW, -1.0, val)
    out[big] = val
    return out


def _selftest():  # pragma: no cover - exercised by tests
    xs = np.array([-800.0, -50.0, -1e-8, 0.0, 1e-8, 50.0, 800.0])
    b = bernoulli(xs)
    d = bernoulli_deriv(xs)
    assert np.all(np.isfinite(b)) and np.all(np.isfinite(d))
    # compare central difference away from the branches
    h = 1e-6
    mid = np.array([-3.0, -0.5, -0.1, 0.1, 0.5, 3.0])
    fd = (bernoulli(mid + h) - bernoulli(mid - h)) / (2 * h)
    assert np.max(np.abs(fd - bernoulli_deriv(mid))) < 1e-6
