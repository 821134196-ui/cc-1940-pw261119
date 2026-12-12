"""Immutable, validated problem specification for the 1-D PNP solver."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .constants import EPS0, F, R


class SpecError(ValueError):
    """Raised when a problem specification is physically or structurally invalid."""


@dataclass(frozen=True)
class Segment:
    """A piecewise-constant membrane partition-coefficient region.

    ``x0``/``x1`` are normalised positions in [0, 1].  ``coefficient`` is the
    partition coefficient K of the owning species inside the segment: the
    membrane concentration is ``c = K * a`` where the activity ``a`` is
    continuous.  The wall values of ``a`` equal the bath concentrations.
    """

    x0: float
    x1: float
    coefficient: float

    @property
    def coefficients(self) -> tuple[float, ...]:
        """Backwards-compatible tuple view of the single coefficient."""
        return (self.coefficient,)


@dataclass(frozen=True)
class Species:
    name: str
    charge: float
    diffusivity: float  # m^2/s
    segments: tuple[Segment, ...]

    @property
    def breakpoints(self) -> tuple[float, ...]:
        pts = set()
        for seg in self.segments:
            for p in (seg.x0, seg.x1):
                if 0.0 < p < 1.0:
                    pts.add(round(p, 15))
        return tuple(sorted(pts))


@dataclass(frozen=True)
class Side:
    concentrations: tuple[float, ...]  # mol/m^3, per species
    potential: float = 0.0  # V


@dataclass(frozen=True)
class Problem:
    species: tuple[Species, ...]
    left: Side
    right: Side
    thickness: float = 1e-4  # m
    relative_permittivity: float = 78.4
    temperature: float = 298.15  # K
    nodes: int = 4001
    points_per_debye: float = 0.5
    label: str = ""

    # ---- derived quantities -------------------------------------------------
    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def thermal_voltage(self) -> float:
        return R * self.temperature / F

    @property
    def bath_scale(self) -> float:
        """Concentration scale used to non-dimensionalise the unknowns."""
        vals = [c for side in (self.left, self.right) for c in side.concentrations]
        return max(max(vals, default=0.0), 1e-30)

    @property
    def max_partition(self) -> float:
        vals = [seg.coefficient for s in self.species for seg in s.segments]
        return max(vals) if vals else 1.0

    def segment_at(self, x: float) -> int:
        """Index of the segment containing normalised position ``x``."""
        for idx, seg in enumerate(self.species[0].segments):
            if x < seg.x1 or idx == len(self.species[0].segments) - 1:
                return idx
        return len(self.species[0].segments) - 1

    @property
    def breakpoints(self) -> tuple[float, ...]:
        pts = set()
        for s in self.species:
            pts.update(s.breakpoints)
        return tuple(sorted(pts))

    def canonical(self) -> dict[str, Any]:
        """Deterministic JSON-compatible representation used for hashing."""
        return {
            "species": [
                {
                    "name": s.name,
                    "charge": _num(s.charge),
                    "diffusivity": _num(s.diffusivity),
                    "segments": [
                        {"x0": _num(g.x0), "x1": _num(g.x1),
                         "coefficient": _num(g.coefficient)}
                        for g in s.segments
                    ],
                }
                for s in self.species
            ],
            "left": {"concentrations": [_num(c) for c in self.left.concentrations],
                     "potential": _num(self.left.potential)},
            "right": {"concentrations": [_num(c) for c in self.right.concentrations],
                      "potential": _num(self.right.potential)},
            "thickness": _num(self.thickness),
            "relative_permittivity": _num(self.relative_permittivity),
            "temperature": _num(self.temperature),
            "nodes": int(self.nodes),
            "points_per_debye": _num(self.points_per_debye),
            "label": self.label,
        }

    def input_hash(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


def _num(x: float) -> float:
    """Canonical numeric rendering: -0 -> 0, ints stay ints."""
    x = float(x)
    if x == 0.0:
        return 0
    if x.is_integer() and abs(x) < 1e15:
        return int(x)
    return x


def _finite(value: Any, what: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"{what} must be a number") from exc
    if not math.isfinite(v):
        raise SpecError(f"{what} must be finite")
    return v


def validate(problem: Problem) -> None:
    """Raise :class:`SpecError` when the problem is not well posed."""
    if not problem.species:
        raise SpecError("at least one species is required")
    if problem.n_species > 8:
        raise SpecError("at most 8 species are supported")
    names = [s.name for s in problem.species]
    if len(set(names)) != len(names):
        raise SpecError("species names must be unique")
    for s in problem.species:
        if not s.name or len(s.name) > 64:
            raise SpecError("species names must be 1..64 characters")
        _finite(s.charge, f"charge of {s.name}")
        if abs(s.charge) > 8:
            raise SpecError(f"|charge| of {s.name} exceeds 8")
        d = _finite(s.diffusivity, f"diffusivity of {s.name}")
        if d <= 0:
            raise SpecError(f"diffusivity of {s.name} must be > 0")
        if not s.segments:
            raise SpecError(f"{s.name} needs at least one partition segment")
        prev_end = 0.0
        for seg in s.segments:
            x0 = _finite(seg.x0, "segment x0")
            x1 = _finite(seg.x1, "segment x1")
            if not (0.0 <= x0 < x1 <= 1.0):
                raise SpecError("partition segments need 0 <= x0 < x1 <= 1")
            if abs(x0 - prev_end) > 1e-12:
                raise SpecError("partition segments must tile [0, 1] without gaps")
            prev_end = x1
            kv = _finite(seg.coefficient, "partition coefficient")
            if kv <= 0:
                raise SpecError("partition coefficients must be > 0")
        if abs(prev_end - 1.0) > 1e-12:
            raise SpecError("partition segments must cover the whole film")

    # every species must share the same breakpoints so that a single mesh can
    # place nodes on every interface
    ref = problem.species[0].breakpoints
    for s in problem.species[1:]:
        if s.breakpoints != ref:
            raise SpecError("all species must use the same partition breakpoints")

    for side, label in ((problem.left, "left"), (problem.right, "right")):
        if len(side.concentrations) != problem.n_species:
            raise SpecError(f"{label} boundary needs one concentration per species")
        for c in side.concentrations:
            cv = _finite(c, f"{label} concentration")
            if cv < 0:
                raise SpecError("concentrations must be >= 0")
        _finite(side.potential, f"{label} potential")

    if _finite(problem.thickness, "thickness") <= 0:
        raise SpecError("thickness must be > 0")
    eps_r = _finite(problem.relative_permittivity, "relative_permittivity")
    if not (1.0 <= eps_r <= 1e5):
        raise SpecError("relative_permittivity must be in [1, 1e5]")
    temp = _finite(problem.temperature, "temperature")
    if not (100.0 <= temp <= 1000.0):
        raise SpecError("temperature must be in [100, 1000] K")
    if not (8 <= int(problem.nodes) <= 1_000_000):
        raise SpecError("nodes must be in [8, 1000000]")
    ppd = _finite(problem.points_per_debye, "points_per_debye")
    if not (0.1 <= ppd <= 20.0):
        raise SpecError("points_per_debye must be in [0.1, 20]")

    # Baths may be non-neutral (that is a valid membrane setup), but a warning
    # is emitted by the solver; no hard error here.


def from_payload(payload: dict[str, Any]) -> Problem:
    """Build a :class:`Problem` from the JSON API payload."""
    if not isinstance(payload, dict):
        raise SpecError("body must be a JSON object")

    species_raw = payload.get("species")
    if not isinstance(species_raw, list):
        raise SpecError("species must be a list")

    names = []
    species: list[Species] = []
    for item in species_raw:
        if not isinstance(item, dict):
            raise SpecError("each species must be an object")
        name = item.get("name")
        if not isinstance(name, str):
            raise SpecError("species.name must be a string")
        names.append(name)
        segs_raw = item.get("partition_segments", item.get("segments"))
        if not isinstance(segs_raw, list):
            raise SpecError(f"{name}: partition_segments must be a list")
        segs = []
        for seg in segs_raw:
            if not isinstance(seg, dict):
                raise SpecError(f"{name}: segment must be an object")
            if "coefficient" in seg:
                coeff = seg["coefficient"]
            elif "coefficients" in seg:
                coeff = seg["coefficients"]
                if isinstance(coeff, list):
                    if len(coeff) != 1:
                        raise SpecError(
                            f"{name}: segment.coefficient must be a single number")
                    coeff = coeff[0]
            else:
                raise SpecError(f"{name}: segment needs a 'coefficient'")
            if isinstance(coeff, bool) or not isinstance(coeff, (int, float)):
                raise SpecError(f"{name}: segment.coefficient must be a number")
            segs.append(Segment(float(seg.get("x0", 0.0)),
                                float(seg.get("x1", 1.0)),
                                float(coeff)))
        species.append(Species(name=str(name),
                               charge=float(item.get("charge", 0.0)),
                               diffusivity=float(item.get("diffusivity_m2_s",
                                                          item.get("diffusivity", 0.0))),
                               segments=tuple(segs)))

    if not species:
        raise SpecError("species must not be empty")
    n = len(species)

    def side(key: str) -> Side:
        raw = payload.get(key)
        if not isinstance(raw, dict):
            raise SpecError(f"{key} boundary is required")
        conc = raw.get("concentrations")
        if isinstance(conc, dict):
            missing = [nm for nm in names if nm not in conc]
            if missing:
                raise SpecError(f"{key} boundary missing species: {missing}")
            values = tuple(float(conc[nm]) for nm in names)
        elif isinstance(conc, list):
            if len(conc) != n:
                raise SpecError(f"{key}.concentrations needs {n} values")
            values = tuple(float(c) for c in conc)
        else:
            raise SpecError(f"{key}.concentrations must be a list or object")
        return Side(concentrations=values,
                    potential=float(raw.get("potential_v", raw.get("potential", 0.0))))

    geom = payload.get("geometry", {})
    if not isinstance(geom, dict):
        raise SpecError("geometry must be an object")
    mesh = payload.get("mesh", {})
    if not isinstance(mesh, dict):
        raise SpecError("mesh must be an object")
    opts = payload.get("options", {})
    if not isinstance(opts, dict):
        raise SpecError("options must be an object")

    problem = Problem(
        species=tuple(species),
        left=side("left"),
        right=side("right"),
        thickness=float(geom.get("thickness_m", 1e-4)),
        relative_permittivity=float(geom.get("relative_permittivity", 78.4)),
        temperature=float(payload.get("temperature_k", 298.15)),
        nodes=int(mesh.get("nodes", opts.get("nodes", 4001))),
        points_per_debye=float(mesh.get("points_per_debye", 0.5)),
        label=str(payload.get("label", "")),
    )
    validate(problem)
    return problem
