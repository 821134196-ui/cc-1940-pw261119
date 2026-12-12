"""Mesh generation for the 1-D PNP problem.

The Debye length inside the membrane can be orders of magnitude smaller than the
film thickness, so a uniform mesh would need millions of unknowns just to
resolve the space-charge layers.  We use a symmetric tanh grading near both
electrodes, with the wall spacing chosen as a fraction of the thinnest local
Debye length.

The discrete wall spacing of a tanh mesh is a monotone function of the grading
strength ``beta`` with an inexpensive closed form, so we solve for ``beta`` with
a scalar bisection.  The mesh cost is O(N) and independent of the layer width.
If even the optimal grading cannot resolve the layer (e.g. 100k nodes against a
1e-7 ratio), the mesh degrades gracefully to uniform and the returned flag is
False, letting the caller warn instead of silently producing an under-resolved
profile.
"""

from __future__ import annotations

import math

import numpy as np

_MAX_BETA = 60.0


def _first_cell(beta: float, n_cells: int) -> float:
    """Exact spacing of the first cell of the tanh mesh with ``n_cells``."""
    d = 2.0 / n_cells  # 2 * (xi[1] - xi[0])
    tb = math.tanh(beta)
    t = math.tanh(beta * (d - 1.0))
    # x = 0.5 * (1 + tanh(beta(2xi-1)) / tanh(beta))
    return 0.5 * (1.0 + t / tb) - 0.0


def _mesh(N: int, beta: float) -> np.ndarray:
    xi = np.linspace(0.0, 1.0, N)
    return 0.5 * (1.0 + np.tanh(beta * (2.0 * xi - 1.0)) / math.tanh(beta))


def graded_mesh(N: int, lambda_over_L: float, *, points_per_debye: float = 0.5):
    """Return ``(x, resolved)`` for a dimensionless mesh on [0, 1].

    ``x`` has N nodes including both walls.  ``resolved`` is True when the wall
    spacing is at most ``lambda_over_L / points_per_debye``.  The mesh is always
    symmetric, strictly increasing, and exactly spans [0, 1].
    """
    xi = np.linspace(0.0, 1.0, N)
    if N < 8 or lambda_over_L <= 0.0:
        return xi, False

    # ``points_per_debye`` nodes per Debye length means spacing lambda / ppd
    target = lambda_over_L / max(points_per_debye, 1e-6)
    if target >= 1.0 / (N - 1):
        return xi, True  # uniform already resolves the layer

    def first(beta: float) -> float:
        return _first_cell(beta, N - 1)

    lo, hi = 1e-9, _MAX_BETA
    if first(hi) > target:
        return xi, False
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if first(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13 * (1.0 + hi):
            break
    x = _mesh(N, 0.5 * (lo + hi))
    if not np.all(np.diff(x) > 0.0):
        return xi, False
    return x, True
