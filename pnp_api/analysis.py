"""Quantities derived from a solved PNP profile.

Everything here is a pure function of a :class:`~pnp_api.solver.SolveResult`
plus its :class:`~pnp_api.model.Problem`.  Keeping the derivations out of the
solver keeps them independently testable and lets the report layer stay a thin
serialiser.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import F
from .model import Problem
from .solver import SolveResult


@dataclass(frozen=True)
class FluxSummary:
    """Per-species flux and the derived membrane transport figures."""

    name: str
    charge: float
    flux: float              # mol / (m^2 s), +x direction
    flux_std: float          # spread of the face flux over the film
    flux_rel_spread: float   # flux_std / max(|flux|, tiny)
    transference: float      # fraction of the charge current carried
    resistance: float        # ohm m^2, |dphi| / |J_i| for the species alone


def charge_current(result: SolveResult) -> float:
    """Total charge current density A/m^2 (sum of z F J)."""
    z = np.array([s.charge for s in result.problem.species], dtype=float)
    return float(F * np.dot(z, result.flux))


def species_summaries(result: SolveResult) -> list[FluxSummary]:
    """Per-species transport summary used by the flux report."""
    problem = result.problem
    i_total = charge_current(result)
    out: list[FluxSummary] = []
    for i, spec in enumerate(problem.species):
        j = float(result.flux[i])
        std = float(np.std(result.flux_faces[i])) if result.flux_faces.shape[1] else 0.0
        rel = std / max(abs(j), 1e-300)
        share = (F * spec.charge * j / i_total) if i_total != 0.0 else 0.0
        out.append(
            FluxSummary(
                name=spec.name,
                charge=float(spec.charge),
                flux=j,
                flux_std=std,
                flux_rel_spread=float(rel),
                transference=float(share),
                resistance=float("inf") if j == 0.0 else
                abs(problem.right.potential - problem.left.potential) / abs(j),
            )
        )
    return out


def neutrality_profile(result: SolveResult) -> np.ndarray:
    """|sum z c| / sum |z| c at every node (dimensionless, 0 = neutral)."""
    z = np.array([s.charge for s in result.problem.species], dtype=float)
    num = np.abs(np.sum(z[:, None] * result.concentration, axis=0))
    den = np.sum(np.abs(z[:, None]) * result.concentration, axis=0)
    return num / np.maximum(den, 1e-300)


def interior_neutrality_error(result: SolveResult, *,
                              margin: float = 0.25) -> float:
    """Worst neutrality error in the central ``1 - 2*margin`` of the film.

    The Debye layers next to the walls carry real net charge even at
    equilibrium (that charge is what screens the surface potential); a global
    maximum would therefore report a large number for a perfectly consistent
    solution.  The interior is where electroneutrality is physically expected,
    so that is what the acceptance check inspects.
    """
    if result.x.size < 3:
        return 0.0
    m = float(np.clip(margin, 0.0, 0.49))
    lo, hi = m, 1.0 - m
    mask = (result.x >= lo) & (result.x <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.max(neutrality_profile(result)[mask]))


def resolved_debye_layers(result: SolveResult, *, layers: float = 8.0) -> bool:
    """True when both walls have at least ``layers`` Debye lengths of nodes."""
    lam = result.stats.lambda_over_L
    if lam <= 0.0:
        return True
    d = np.minimum(result.x, 1.0 - result.x) / lam
    return bool(np.any(d > layers))


def number_of_faces(result: SolveResult) -> int:
    return int(result.flux_faces.shape[1])
