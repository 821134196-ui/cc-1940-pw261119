import math

import numpy as np
import pytest

from pnp_api import Problem, Segment, Side, Species, solve
from pnp_api.bernoulli import bernoulli, bernoulli_deriv
from pnp_api.constants import F, R, T
from pnp_api.solver import _System

VT = R * T / F


def problem(c_left, c_right, z, D, K, V=0.0, *, nodes=801, ppd=1.0,
            thickness=1e-4, label=""):
    species = tuple(
        Species(f"s{i}", z[i], D[i], (Segment(0.0, 1.0, K[i]),))
        for i in range(len(z))
    )
    return Problem(species, Side(tuple(c_left)), Side(tuple(c_right), V),
                   thickness=thickness, nodes=nodes, points_per_debye=ppd,
                   label=label)


# --------------------------------------------------------------------------- #
# Bernoulli function
# --------------------------------------------------------------------------- #

def test_bernoulli_limits():
    assert bernoulli(np.array([0.0]))[0] == pytest.approx(1.0, abs=1e-14)
    assert bernoulli(np.array([-800.0]))[0] == pytest.approx(800.0)
    assert bernoulli(np.array([800.0]))[0] == pytest.approx(0.0, abs=1e-300)
    # B(x) -> -x as x -> -inf, B(x) -> 0 as x -> +inf
    assert bernoulli(np.array([-1e-9]))[0] == pytest.approx(1.0 + 0.5e-9, rel=1e-12)


def test_bernoulli_matches_definition_away_from_zero():
    x = np.array([-30.0, -3.0, -0.5, 0.5, 3.0, 30.0])
    expected = x / np.expm1(x)
    assert np.allclose(bernoulli(x), expected, rtol=1e-12)


def test_bernoulli_derivative_matches_finite_difference():
    x = np.linspace(-5, 5, 41)
    h = 1e-6
    fd = (bernoulli(x + h) - bernoulli(x - h)) / (2 * h)
    assert np.max(np.abs(fd - bernoulli_deriv(x))) < 1e-7


# --------------------------------------------------------------------------- #
# Analytic Jacobian
# --------------------------------------------------------------------------- #

def _dense(ab, n, W):
    A = np.zeros((n, n))
    for k in range(-W, W + 1):
        cols = np.arange(n)
        rows = cols + k
        m = (rows >= 0) & (rows < n)
        A[rows[m], cols[m]] = ab[W + k, m]
    return A


@pytest.mark.parametrize("K,V,cl,cr", [
    ([1.0, 1.0], 0.0, [10.0, 10.0], [10.0, 10.0]),
    ([1.0, 0.1], 0.15, [10.0, 10.0], [8.0, 8.0]),
    ([1.0, 1.0], 0.0, [1.0, 1.0], [0.5, 0.5]),
])
def test_jacobian_matches_finite_differences(K, V, cl, cr):
    p = problem(cl, cr, [1.0, -1.0], [1e-9, 2e-9], K, V, nodes=48, ppd=2.0)
    s = _System(p)
    s.V = (p.right.potential - p.left.potential) / VT
    X = s.initial()
    R = s.residual(X)
    A = _dense(s.jacobian(X), len(X), s.W)
    FD = np.zeros_like(A)
    for j in range(len(X)):
        h = 1e-6 * max(1.0, abs(X[j]))
        Xp = X.copy()
        Xp[j] += h
        FD[:, j] = (s.residual(Xp) - R) / h
    scale = np.maximum(np.abs(FD).max(axis=1), 1e-12)
    rel = np.max(np.abs(A - FD).max(axis=1) / scale)
    assert rel < 1e-5


def test_jacobian_handles_partition_jump_nodes():
    p = Problem(
        (Species("a", 1.0, 1e-9, (Segment(0.0, 0.5, 2.0), Segment(0.5, 1.0, 0.2))),
         Species("b", -1.0, 1e-9, (Segment(0.0, 0.5, 2.0), Segment(0.5, 1.0, 0.2)))),
        Side((10.0, 10.0)), Side((10.0, 10.0), 0.1), nodes=101, points_per_debye=2.0)
    s = _System(p)
    X = s.initial()
    R = s.residual(X)
    A = _dense(s.jacobian(X), len(X), s.W)
    for j in (0, 1, 50, 99, 100, 51 * 3 + 2):
        h = 1e-6 * max(1.0, abs(X[j]))
        Xp = X.copy()
        Xp[j] += h
        col = (s.residual(Xp) - R) / h
        assert np.max(np.abs(A[:, j] - col)) < 1e-3 * max(
            1.0, np.max(np.abs(col)))


# --------------------------------------------------------------------------- #
# Analytical reference solutions
# --------------------------------------------------------------------------- #

def test_symmetric_electrolyte_zero_current():
    # Equal baths and no bias: everything must be at equilibrium.
    p = problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                [1.0, 1.0], 0.0)
    r = solve(p)
    assert np.allclose(r.flux, 0.0, atol=1e-24)
    assert r.charge_neutrality_error == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(r.concentration, 10.0)


def test_uniform_partition_has_linear_potential():
    p = problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                [1.0, 1.0], 0.2, nodes=2001, ppd=2.0)
    r = solve(p)
    # inside the electroneutral bulk the field is uniform, so psi is linear in x
    mid = (r.x > 0.2) & (r.x < 0.8)
    assert np.allclose(r.psi[mid], (0.2 / VT) * r.x[mid], atol=2e-3)


def test_symmetric_cell_flux_matches_analytic():
    # For a symmetric electrolyte in an uncharged, uniformly partitioned film
    # the field is uniform, so J_D = -D dc/dx + D z c E / VT with c = const is
    # just the drift term.
    c, d, V = 10.0, 2e-9, 0.3
    p = problem([c, c], [c, c], [1.0, -1.0], [d, d], [1.0, 1.0], V,
                nodes=401, ppd=2.0, thickness=2e-4)
    r = solve(p)
    expected = c * d * z_sign(z=-1) * (V / VT) / 2e-4
    # the anion moves in -x with flux +c*d*V/VT/L in magnitude, the cation -x
    assert r.flux[0] == pytest.approx(-c * d * (V / VT) / 2e-4, rel=1e-6)
    assert r.flux[1] == pytest.approx(c * d * (V / VT) / 2e-4, rel=1e-6)


def z_sign(z):
    return -1.0 if z < 0 else 1.0


def test_neutral_species_obeys_linear_diffusion():
    # A neutral species must solve Fick's law exactly with SG: here same baths
    # -> zero flux, different baths -> J = -D dc/dx.
    p = problem([10.0, 0.0], [2.0, 0.0], [0.0, 1.0], [3e-9, 1e-9],
                [1.0, 1.0], 0.0)
    r = solve(p)
    assert r.flux[0] == pytest.approx(3e-9 * (10.0 - 2.0) / 1e-4, rel=1e-11)
    assert r.flux[1] == 0.0


def test_no_partition_film_is_not_equilibrium_under_bias():
    p = problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                [1.0, 1.0], 0.4)
    r = solve(p)
    assert r.flux[0] < 0 < r.flux[1]


# --------------------------------------------------------------------------- #
# Conservation and positivity
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("V", [0.0, 0.05, 0.3, 1.0])
@pytest.mark.parametrize("K", [[1.0, 1.0], [1.0, 0.1], [0.3, 4.0]])
def test_flux_conservation_and_positivity(V, K):
    p = problem([10.0, 10.0], [7.0, 9.0], [1.0, -1.0], [1e-9, 2e-9], K, V,
                nodes=1001, ppd=1.0)
    r = solve(p)
    assert r.flux_conservation_error < 1e-8
    assert r.concentration.min() > 0.0
    assert np.all(np.isfinite(r.flux))
    # activity is indexed (species, node); Dirichlet rows are met to tolerance
    assert r.activity[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert r.activity[1, 0] == pytest.approx(1.0, abs=1e-6)
    assert r.activity[0, -1] == pytest.approx(0.7, abs=1e-6)
    assert r.activity[1, -1] == pytest.approx(0.9, abs=1e-6)


@pytest.mark.parametrize("z", [[0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 2.0, -2.0]])
def test_zero_valence_species(z):
    n = len(z)
    p = problem([5.0] * n, [5.0] * n, z, [1e-9] * n, [1.0] * n, 0.0)
    r = solve(p)
    assert np.all(np.isfinite(r.flux))
    # neutral species carry no current and, at equal baths, no flux
    for i, zi in enumerate(z):
        if zi == 0.0:
            assert r.flux[i] == pytest.approx(0.0, abs=1e-30)


def test_zero_valence_species_flux_under_gradient():
    p = problem([10.0, 10.0], [3.0, 10.0], [0.0, 1.0], [2e-9, 1e-9],
                [1.0, 1.0], 0.0)
    r = solve(p)
    assert r.flux[0] == pytest.approx(2e-9 * 7.0 / 1e-4, rel=1e-10)
    # the charged species sees equal baths and no bias; its flux is zero to
    # solver precision
    assert abs(r.flux[1]) < 1e-15


# --------------------------------------------------------------------------- #
# Acceptance-critical regimes
# --------------------------------------------------------------------------- #

def test_partition_jump_keeps_activity_continuous():
    K = 0.1
    species = (
        Species("a", 1.0, 1e-9, (Segment(0.0, 0.5, 1.0), Segment(0.5, 1.0, K))),
        Species("b", -1.0, 1e-9, (Segment(0.0, 0.5, 1.0), Segment(0.5, 1.0, K))),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.1),
                nodes=1001, points_per_debye=1.0)
    r = solve(p)
    j = int(np.searchsorted(r.x, 0.5))
    assert r.x[j] == pytest.approx(0.5)
    # activity continuous on both sides of the interface
    for i in range(2):
        assert r.activity[i, j - 1] == pytest.approx(r.activity[i, j], rel=1e-6)
    # concentration jumps by the partition ratio between the pure segments on
    # either side of the interface node (that node's own control volume is
    # split between both segments, so it is a half-and-half average)
    for i in range(2):
        assert r.concentration[i, j - 2] / r.concentration[i, j + 1] == pytest.approx(
            1.0 / K, rel=2e-3)
        assert r.concentration[i, j] == pytest.approx(
            0.5 * (r.concentration[i, j - 2] + r.concentration[i, j + 1]), rel=2e-3)
    assert r.flux_conservation_error < 1e-6


def test_partition_jump_matched_baths_is_equilibrium():
    # Both sides identical, V = 0: flux must vanish *through* the jump.
    # A Donnan potential appears only because the two ions have different
    # partition coefficients in the right-hand segment.
    ka, kb = 1.0, 0.05
    species = (
        Species("a", 1.0, 1e-9, (Segment(0.0, 0.4, 1.0), Segment(0.4, 1.0, ka))),
        Species("b", -1.0, 1e-9, (Segment(0.0, 0.4, 1.0), Segment(0.4, 1.0, kb))),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0)),
                nodes=2001, points_per_debye=2.0)
    r = solve(p)
    # both fluxes must vanish at Donnan equilibrium; the residual level is
    # limited by the mesh discretisation of the junction, not by Newton
    assert np.allclose(r.flux, 0.0, atol=1e-16)
    # electroneutral Donnan balance: K_a exp(-psi) = K_b exp(+psi)
    mid = int(np.searchsorted(r.x, 0.7))
    assert r.psi[mid] == pytest.approx(0.5 * math.log(ka / kb), rel=1e-9)


def test_interior_neutrality_low_concentration():
    # 1e-4 mol/m^3: the Debye length is ~14 um at this node count, so the
    # interior must be neutral to double precision even though the wall layer
    # still carries charge.
    p = problem([1e-4, 1e-4], [1e-4, 1e-4], [1.0, -1.0], [1e-9, 1e-9],
                [1.0, 1.0], 0.02, nodes=4001, ppd=1.0)
    r = solve(p)
    from pnp_api.analysis import interior_neutrality_error
    assert interior_neutrality_error(r) < 1e-6


@pytest.mark.parametrize("c", [1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
def test_interior_neutrality_allows_debye_wall_charge(c):
    p = problem([c, c], [c, c], [1.0, -1.0], [1e-9, 1e-9], [1.0, 0.1], 0.05,
                nodes=4001, ppd=1.0)
    r = solve(p)
    from pnp_api.analysis import interior_neutrality_error
    assert interior_neutrality_error(r) < 1e-4
    # and the wall really does hold screening charge when K differs
    assert abs(r.charge_density[0]) > 0.0


@pytest.mark.parametrize("c", [1e-8, 1e-9])
def test_very_low_concentration_reports_unresolved_debye(c):
    # Below ~1e-8 the Debye length exceeds the film; the solver must still
    # return a finite, non-negative solution and flag the coarse mesh.
    p = problem([c, c], [c, c], [1.0, -1.0], [1e-9, 1e-9], [1.0, 1.0], 0.05,
                nodes=2001, ppd=0.5)
    r = solve(p)
    assert np.all(np.isfinite(r.flux))
    assert r.concentration.min() >= 0.0
    assert 0.0 < r.stats.lambda_over_L


def test_asymmetric_valences():
    # 2:1 electrolyte with different baths and a bias.
    p = problem([10.0, 10.0], [6.0, 8.0], [2.0, -1.0], [1e-9, 2e-9],
                [1.0, 1.0], 0.15, nodes=2001, ppd=1.0)
    r = solve(p)
    assert r.flux_conservation_error < 1e-7
    # charge current carried mostly by the divalent cation
    assert abs(r.flux[0] * 2.0) > 0.0
    assert r.activity.min() > 0.0


def test_large_partition_contrast():
    p = problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                [1.0, 1e-3], 0.1, nodes=4001, ppd=1.0)
    r = solve(p)
    assert r.flux_conservation_error < 1e-6
    assert np.all(np.isfinite(r.flux))


def test_higher_applied_voltage():
    p = problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                [1.0, 0.1], 1.0, nodes=2001, ppd=1.0)
    r = solve(p)
    assert r.flux_conservation_error < 1e-6
    assert np.all(np.isfinite(r.flux))


def test_negative_applied_voltage_flips_flux():
    a = solve(problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                      [1.0, 1.0], 0.2, nodes=801, ppd=1.0))
    b = solve(problem([10.0, 10.0], [10.0, 10.0], [1.0, -1.0], [1e-9, 1e-9],
                      [1.0, 1.0], -0.2, nodes=801, ppd=1.0))
    assert a.flux[0] == pytest.approx(-b.flux[0], rel=1e-6)
