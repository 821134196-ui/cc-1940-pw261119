import numpy as np
import pytest

from pnp_api import Problem, Segment, Side, Species, solve
from pnp_api import analysis


def make(K=(1.0, 1.0), V=0.1, cL=10.0, cR=10.0, nodes=1001):
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, K[0]),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, K[1]),)),
    )
    return Problem(species, Side((cL, cL)), Side((cR, cR), V),
                   nodes=nodes, points_per_debye=1.0)


def test_charge_current_matches_fluxes():
    r = solve(make())
    i = analysis.charge_current(r)
    assert i == pytest.approx(96485.33212 * (r.flux[0] - r.flux[1]))


def test_transference_sums_to_one():
    r = solve(make(V=0.2))
    summaries = analysis.species_summaries(r)
    assert sum(s.transference for s in summaries) == pytest.approx(1.0)


def test_zero_current_has_zero_transference():
    r = solve(make(V=0.0))
    for s in analysis.species_summaries(r):
        assert s.transference == 0.0


def test_resistance_definition():
    r = solve(make(V=0.2))
    for summary in analysis.species_summaries(r):
        if summary.flux != 0.0:
            assert summary.resistance == pytest.approx(0.2 / abs(summary.flux))


def test_neutrality_profile_zero_for_uniform_membrane():
    r = solve(make())
    scale = np.sum(np.abs(r.concentration), axis=0)
    assert np.all(np.abs(r.charge_density) <= 1e-13 * scale)


def test_interior_neutrality_masks_walls():
    r = solve(make(K=(1.0, 0.1)))
    assert analysis.interior_neutrality_error(r, margin=0.0) > 0.1
    assert analysis.interior_neutrality_error(r, margin=0.25) < 1e-6


def test_resolved_debye_layers_flag():
    fine = solve(make(nodes=4001))
    assert analysis.resolved_debye_layers(fine) is True


def test_flux_summary_spread_is_relative():
    r = solve(make(V=0.1))
    for summary in analysis.species_summaries(r):
        if summary.flux != 0.0:
            assert summary.flux_rel_spread == pytest.approx(
                summary.flux_std / abs(summary.flux))
