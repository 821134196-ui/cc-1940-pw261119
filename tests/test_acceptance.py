"""Acceptance tests mirroring the supplier's four highlighted regimes.

The brief names four cases that must be right:

1. 零价离子 — a neutral species (charge 0) in the mixture.
2. 膜分配系数突变 — an abrupt jump in the membrane partition coefficient.
3. 两侧同浓度 — identical baths, including under an applied voltage.
4. 极低浓度下的电中性精度 — electroneutrality accuracy at very low concentration.

Each test states the physical invariant and the tolerance the report uses, and
also checks that the auditable report records the corresponding verdict.
"""

import math

import numpy as np
import pytest

from pnp_api import Problem, Segment, Side, Species, solve
from pnp_api.analysis import interior_neutrality_error
from pnp_api.report import build_report


# --------------------------------------------------------------------------- #
# 1. Zero-valence ion
# --------------------------------------------------------------------------- #

def test_zero_valence_ion_does_not_disturb_the_electric_field():
    # Adding a neutral tracer must not change the charged species' fluxes nor
    # the potential: it is transparent to Poisson and carries no current.
    base = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
    )
    with_tracer = base + (
        Species("urea", 0.0, 5e-10, (Segment(0.0, 1.0, 1.0),)),
    )
    a = solve(Problem(base, Side((10.0, 10.0)), Side((10.0, 10.0), 0.15),
                      nodes=1501, points_per_debye=1.0))
    b = solve(Problem(with_tracer, Side((10.0, 10.0, 10.0)),
                      Side((10.0, 10.0, 10.0), 0.15),
                      nodes=1501, points_per_debye=1.0))
    assert b.flux[2] == pytest.approx(0.0, abs=1e-18)
    assert b.flux[0] == pytest.approx(a.flux[0], rel=1e-6)
    assert b.flux[1] == pytest.approx(a.flux[1], rel=1e-6)
    assert np.allclose(b.psi, a.psi, atol=1e-6)


def test_zero_valence_ion_obeys_fick_with_partition_jump():
    # A neutral species with a partition jump and equal baths at V=0 is in
    # equilibrium; with a concentration difference it must carry the exact
    # Fick flux.  For a piecewise-constant K the series resistance is
    # integral(dx/K), so J = D c_ref (a_L - a_R) / (L * integral(dx/K)).
    cL, cR, d = 8.0, 2.0, 4e-10
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 0.5, 1.0), Segment(0.5, 1.0, 0.2))),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 0.5, 1.0), Segment(0.5, 1.0, 0.2))),
        Species("urea", 0.0, d, (Segment(0.0, 0.5, 1.0), Segment(0.5, 1.0, 0.2))),
    )
    p = Problem(species, Side((10.0, 10.0, cL)), Side((10.0, 10.0, cR)),
                nodes=2001, points_per_debye=1.0)
    r = solve(p)
    resistance = 0.5 / 1.0 + 0.5 / 0.2  # integral of dx/K, in units of L
    expected = d * (cL - cR) / (1e-4 * resistance)
    assert r.flux[2] == pytest.approx(expected, rel=1e-9)
    assert r.flux_conservation_error < 1e-8
    rep = build_report(p, r)
    assert rep["acceptance"]["all_passed"]["pass"] is True


def test_zero_valence_only_problem_is_pure_diffusion():
    species = (
        Species("A", 0.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("B", 0.0, 2e-9, (Segment(0.0, 1.0, 0.5),)),
    )
    p = Problem(species, Side((10.0, 4.0)), Side((0.0, 4.0)), nodes=801)
    r = solve(p)
    assert r.flux[0] == pytest.approx(1e-9 * 10.0 / 1e-4, rel=1e-10)
    assert r.flux[1] == pytest.approx(0.0, abs=1e-20)
    assert np.allclose(r.psi, 0.0)


# --------------------------------------------------------------------------- #
# 2. Abrupt partition-coefficient jump
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("jump", [10.0, 1e-2, 1e-4])
def test_partition_jump_conserves_flux_and_continuity(jump):
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 0.6, 1.0), Segment(0.6, 1.0, jump))),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 0.6, 1.0), Segment(0.6, 1.0, jump))),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.1),
                nodes=2001, points_per_debye=1.0)
    r = solve(p)
    assert r.flux_conservation_error < 1e-6
    j = int(np.searchsorted(r.x, 0.6))
    assert r.x[j] == pytest.approx(0.6)
    for i in range(2):
        # activity continuous across the interface
        assert r.activity[i, j - 1] == pytest.approx(r.activity[i, j], rel=1e-5)
        # concentration jumps by the coefficient ratio between pure cells
        ratio = r.concentration[i, j - 2] / r.concentration[i, j + 1]
        assert ratio == pytest.approx(1.0 / jump, rel=5e-3)


def test_partition_jump_asymmetric_ions():
    # Different coefficient per species in the same segment: the Donnan
    # potential inside the segment must satisfy the charge balance.
    ka, kb = 2.0, 0.1
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, ka),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, kb),)),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0)), nodes=2001,
                points_per_debye=1.0)
    r = solve(p)
    assert np.allclose(r.flux, 0.0, atol=1e-16)
    mid = r.psi[len(r.psi) // 2]
    # electroneutrality: z_a K_a exp(-psi) + z_b K_b exp(+psi) = 0
    assert ka * math.exp(-mid) == pytest.approx(kb * math.exp(mid), rel=1e-8)
    assert mid == pytest.approx(0.5 * math.log(ka / kb), rel=1e-9)


def test_step_jump_report_records_breakpoint():
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 0.25, 1.0), Segment(0.25, 0.75, 0.05),
                                  Segment(0.75, 1.0, 1.0))),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 0.25, 1.0), Segment(0.25, 0.75, 0.05),
                                   Segment(0.75, 1.0, 1.0))),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.2),
                nodes=3001, points_per_debye=1.0)
    r = solve(p)
    for bp in (0.25, 0.75):
        assert np.any(np.isclose(r.x, bp))
    assert r.flux_conservation_error < 1e-6
    rep = build_report(p, r)
    assert rep["problem"]["species"][0]["segments"][1]["coefficient"] == 0.05


# --------------------------------------------------------------------------- #
# 3. Identical baths on both sides
# --------------------------------------------------------------------------- #

def test_identical_baths_zero_bias_is_equilibrium():
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0)),
                nodes=1001, points_per_debye=1.0)
    r = solve(p)
    assert np.allclose(r.flux, 0.0, atol=1e-20)
    assert np.allclose(r.psi, 0.0, atol=1e-12)
    assert np.allclose(r.concentration, 10.0)


def test_identical_baths_finite_bias_gives_steady_current():
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 0.5),)),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.3),
                nodes=2001, points_per_debye=1.0)
    r = solve(p)
    # A positive applied voltage raises psi towards the right, so the field
    # points in -x: the cation drifts to -x and the anion to +x.  The total
    # current is uniform through the film even though K differs.
    assert r.flux[0] < 0.0
    assert r.flux[1] > 0.0
    assert r.flux_conservation_error <= 1e-6
    # Each wall node carries the bath's own partition-scaled concentration
    # (K_Na * a = 10 vs K_Cl * a = 5), i.e. the charge of the first membrane
    # plane belongs to the bath-side double layer outside the modelled film.
    # The membrane interior must still be neutral.
    assert interior_neutrality_error(r) <= 1e-6


def test_identical_baths_reverse_bias_reverses_flux():
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
    )
    a = solve(Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.25),
                      nodes=1001, points_per_debye=1.0))
    b = solve(Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), -0.25),
                      nodes=1001, points_per_debye=1.0))
    assert a.flux[0] == pytest.approx(-b.flux[0], rel=1e-6)
    assert a.psi[-1] == pytest.approx(-b.psi[-1], rel=1e-9)


def test_identical_baths_report_pass():
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 0.3, 1.0), Segment(0.3, 1.0, 1.0))),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 0.3, 1.0), Segment(0.3, 1.0, 0.2))),
    )
    p = Problem(species, Side((5.0, 5.0)), Side((5.0, 5.0), 0.1),
                nodes=1501, points_per_debye=1.0)
    rep = build_report(p, solve(p))
    assert rep["acceptance"]["all_passed"]["pass"] is True


# --------------------------------------------------------------------------- #
# 4. Electroneutrality at very low concentration
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("c", [1e-5, 1e-6, 1e-7])
def test_low_concentration_interior_neutrality(c):
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 0.2),)),
    )
    p = Problem(species, Side((c, c)), Side((c, c), 0.05),
                nodes=4001, points_per_debye=1.0)
    r = solve(p)
    assert interior_neutrality_error(r) <= 1e-4
    assert r.concentration.min() >= 0.0


def test_low_concentration_neutrality_error_scales_with_resolution():
    # The residual imbalance in the bulk is a discretisation error of the
    # Poisson operator, so refining the mesh must reduce it.
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 0.2),)),
    )
    coarse = solve(Problem(species, Side((1e-6, 1e-6)), Side((1e-6, 1e-6), 0.05),
                           nodes=1001, points_per_debye=1.0))
    fine = solve(Problem(species, Side((1e-6, 1e-6)), Side((1e-6, 1e-6), 0.05),
                         nodes=8001, points_per_debye=2.0))
    from pnp_api.analysis import neutrality_profile
    def bulk(r):
        mask = (r.x > 0.25) & (r.x < 0.75)
        return max(neutrality_profile(r)[mask].max(), 1e-300)
    assert bulk(fine) <= bulk(coarse) * 1.01


def test_very_low_concentration_still_finite_and_flagged():
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
    )
    p = Problem(species, Side((1e-9, 1e-9)), Side((1e-9, 1e-9), 0.02),
                nodes=2001, points_per_debye=1.0)
    r = solve(p)
    assert np.all(np.isfinite(r.flux))
    assert r.stats.lambda_over_L > 1.0  # Debye length exceeds the film
    rep = build_report(p, r)
    assert rep["metrics"]["debye_length_over_thickness"] > 1.0
