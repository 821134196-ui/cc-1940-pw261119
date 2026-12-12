import json
import math

import pytest

from pnp_api import Problem, Segment, Side, Species, SpecError, from_payload, validate
from pnp_api.report import canonical_json


def payload(**overrides):
    base = {
        "species": [
            {"name": "Na", "charge": 1, "diffusivity_m2_s": 1e-9,
             "partition_segments": [{"x0": 0.0, "x1": 1.0, "coefficient": 1.0}]},
            {"name": "Cl", "charge": -1, "diffusivity_m2_s": 2e-9,
             "partition_segments": [{"x0": 0.0, "x1": 1.0, "coefficient": 1.0}]},
        ],
        "left": {"concentrations": {"Na": 10.0, "Cl": 10.0}},
        "right": {"concentrations": {"Na": 8.0, "Cl": 8.0}, "potential_v": 0.1},
    }
    base.update(overrides)
    return base


def test_roundtrip_payload():
    p = from_payload(payload())
    assert p.n_species == 2
    assert p.left.concentrations == (10.0, 10.0)
    assert p.right.potential == pytest.approx(0.1)
    assert p.thickness == pytest.approx(1e-4)
    assert p.species[0].segments[0].coefficient == pytest.approx(1.0)


def test_list_concentrations_and_geometry():
    p = from_payload({
        "species": [
            {"name": "A", "charge": 1, "diffusivity": 1e-9,
             "segments": [{"x0": 0, "x1": 1, "coefficient": 2.0}]},
        ],
        "left": {"concentrations": [1.0]},
        "right": {"concentrations": [1.0], "potential": 0.2},
        "geometry": {"thickness_m": 2e-4, "relative_permittivity": 10.0},
        "mesh": {"nodes": 101, "points_per_debye": 2.0},
        "temperature_k": 310.0,
    })
    assert p.thickness == pytest.approx(2e-4)
    assert p.relative_permittivity == pytest.approx(10.0)
    assert p.nodes == 101
    assert p.temperature == pytest.approx(310.0)


def test_legacy_coefficients_list_accepted():
    p = from_payload({
        "species": [
            {"name": "A", "charge": 1, "diffusivity": 1e-9,
             "segments": [{"x0": 0, "x1": 1, "coefficients": [3.0]}]},
        ],
        "left": {"concentrations": [1.0]},
        "right": {"concentrations": [1.0]},
    })
    assert p.species[0].segments[0].coefficient == pytest.approx(3.0)


@pytest.mark.parametrize("body,needle", [
    ({"species": []}, "species"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 0,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}],
      "left": {"concentrations": [1]}, "right": {"concentrations": [1]}},
     "diffusivity"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 0.5, "coefficient": 1}]}],
      "left": {"concentrations": [1]}, "right": {"concentrations": [1]}},
     "cover"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": -1}]}],
      "left": {"concentrations": [1]}, "right": {"concentrations": [1]}},
     "partition"),
    ({"species": [{"name": "A", "charge": 20, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}],
      "left": {"concentrations": [1]}, "right": {"concentrations": [1]}},
     "charge"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}],
      "left": {"concentrations": [1, 2]}, "right": {"concentrations": [1, 2]}},
     "needs 1 values"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}],
      "left": {"concentrations": [-1]}, "right": {"concentrations": [1]}},
     ">= 0"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}],
      "left": {"concentrations": [1]}, "right": {"concentrations": [1]},
      "mesh": {"nodes": 2}}, "nodes"),
    ({"species": [{"name": "A", "charge": 1, "diffusivity": 1e-9,
                   "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}],
      "left": {"concentrations": [1]}, "right": {"concentrations": [1]},
      "temperature_k": 5.0}, "temperature"),
])
def test_invalid_payloads_rejected(body, needle):
    with pytest.raises(SpecError) as exc:
        from_payload(body)
    assert needle.lower() in str(exc.value).lower()


def test_breakpoints_must_match_between_species():
    body = payload()
    body["species"][1]["partition_segments"] = [
        {"x0": 0.0, "x1": 0.3, "coefficient": 1.0},
        {"x0": 0.3, "x1": 1.0, "coefficient": 1.0},
    ]
    with pytest.raises(SpecError, match="breakpoints"):
        from_payload(body)


def test_segments_must_tile_without_gaps():
    body = payload()
    body["species"][0]["partition_segments"] = [
        {"x0": 0.0, "x1": 0.4, "coefficient": 1.0},
        {"x0": 0.5, "x1": 1.0, "coefficient": 1.0},
    ]
    with pytest.raises(SpecError, match="gap|tile"):
        from_payload(body)


def test_duplicate_species_names_rejected():
    body = payload()
    body["species"][1]["name"] = "Na"
    with pytest.raises(SpecError, match="unique"):
        from_payload(body)


def test_missing_side_rejected():
    body = payload()
    del body["right"]
    with pytest.raises(SpecError, match="right boundary"):
        from_payload(body)


def test_bool_coefficient_rejected():
    body = payload()
    body["species"][0]["partition_segments"][0]["coefficient"] = True
    with pytest.raises(SpecError, match="coefficient"):
        from_payload(body)


def test_input_hash_is_deterministic_and_sensitive():
    a = from_payload(payload())
    b = from_payload(payload())
    assert a.input_hash() == b.input_hash()
    changed = payload()
    changed["right"]["potential_v"] = 0.11
    assert from_payload(changed).input_hash() != a.input_hash()


def test_input_hash_ignores_key_order():
    p = payload()
    shuffled = {
        "right": p["right"],
        "left": p["left"],
        "species": list(reversed(p["species"])),
    }
    # reversing species changes the physical ordering, so compare only
    # key-order insensitivity within a fixed species order
    q = json.loads(json.dumps(p))
    q2 = {k: q[k] for k in sorted(q)}
    assert from_payload(q).input_hash() == from_payload(q2).input_hash()


def test_canonical_json_is_stable():
    a = canonical_json({"b": 1, "a": [1, 2]})
    b = canonical_json({"a": [1, 2], "b": 1})
    assert a == b == '{"a":[1,2],"b":1}'


def test_canonical_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})


def test_validate_direct_problem():
    sp = (Species("a", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),)
    p = Problem(sp, Side((1.0,)), Side((1.0,)))
    validate(p)
