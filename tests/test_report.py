import json
import os

import pytest

from pnp_api import Problem, Segment, Side, Species, solve
from pnp_api.report import (FluxLedger, ReportError, build_report,
                            canonical_json, document_hash)


def make_problem(label="", V=0.1):
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 0.1),)),
    )
    return Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), V),
                   nodes=1001, points_per_debye=1.0, label=label)


@pytest.fixture()
def solved():
    p = make_problem("baseline")
    return p, solve(p)


def test_report_has_all_sections(solved):
    p, r = solved
    rep = build_report(p, r, actor="alice", notes="first run")
    assert rep["schema_version"] == "pnp-flux-report/1"
    assert rep["input_hash"] == p.input_hash()
    assert rep["problem"] == p.canonical()
    assert {s["name"] for s in rep["species"]} == {"Na", "Cl"}
    assert rep["actor"] == "alice" and rep["notes"] == "first run"
    for key in ("interior_charge_neutrality_error", "flux_conservation_error",
                "charge_current_density_a_m2", "debye_resolved"):
        assert key in rep["metrics"]
    assert rep["acceptance"]["all_passed"]["pass"] is True
    assert rep["document_sha256"] == document_hash(rep)


def test_report_flux_matches_result(solved):
    p, r = solved
    rep = build_report(p, r)
    for entry, flux in zip(rep["species"], r.flux):
        assert entry["flux_mol_m2_s"] == pytest.approx(flux)


def test_document_hash_detects_tampering(solved):
    p, r = solved
    rep = build_report(p, r)
    assert rep["document_sha256"] == document_hash(rep)
    rep["species"][0]["flux_mol_m2_s"] = 999.0
    assert rep["document_sha256"] != document_hash(rep)


def test_report_is_json_serialisable(solved):
    p, r = solved
    rep = build_report(p, r)
    text = canonical_json(rep)
    assert json.loads(text)["input_hash"] == p.input_hash()
    with pytest.raises(ValueError):
        canonical_json({**rep, "bad": float("nan")})


def test_failed_acceptance_is_reported():
    # 10 mol/m^3 gives a 4.3e-5 Debye ratio; with a handful of nodes the wall
    # spacing cannot resolve it, so the report must record the failure.
    species = (
        Species("Na", 1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1e-9, (Segment(0.0, 1.0, 1.0),)),
    )
    p = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.05),
                nodes=201, points_per_debye=0.5)
    rep = build_report(p, solve(p))
    assert rep["acceptance"]["debye_resolution"]["pass"] is False
    assert rep["acceptance"]["all_passed"]["pass"] is False


def test_ledger_roundtrip(tmp_path):
    p = make_problem()
    rep = build_report(p, solve(p))
    ledger = FluxLedger(str(tmp_path / "reports.jsonl"))
    rec = ledger.append(rep)
    assert rec["seq"] == 0
    assert rec["prev_sha256"] == "0" * 64
    assert ledger.get(rep["document_sha256"])["report"]["input_hash"] == p.input_hash()
    assert ledger.verify() == {"ok": True, "records": 1,
                               "head": rec["record_sha256"]}


def test_ledger_chain_grows(tmp_path):
    ledger = FluxLedger(str(tmp_path / "reports.jsonl"))
    hashes = []
    for k in range(3):
        p = make_problem(label=f"run-{k}", V=0.05 * k)
        rec = ledger.append(build_report(p, solve(p)))
        assert rec["seq"] == k
        hashes.append(rec["record_sha256"])
    recs = ledger.records()
    assert [r["prev_sha256"] for r in recs] == ["0" * 64] + hashes[:-1]
    assert ledger.verify()["ok"] is True


def test_ledger_rejects_tampered_report(tmp_path):
    ledger = FluxLedger(str(tmp_path / "reports.jsonl"))
    rep = build_report(make_problem(), solve(make_problem()))
    bad = json.loads(json.dumps(rep))
    bad["metrics"]["flux_conservation_error"] = 1e9
    with pytest.raises(ReportError, match="document hash"):
        ledger.append(bad)


def test_ledger_detects_history_edit(tmp_path):
    path = tmp_path / "reports.jsonl"
    ledger = FluxLedger(str(path))
    ledger.append(build_report(make_problem(label="a"), solve(make_problem(label="a"))))
    ledger.append(build_report(make_problem(label="b", V=0.2),
                               solve(make_problem(label="b", V=0.2))))
    lines = path.read_text().splitlines()
    record = json.loads(lines[0])
    record["report"]["actor"] = "mallory"
    lines[0] = canonical_json(record)
    path.write_text("\n".join(lines) + "\n")
    verdict = ledger.verify()
    assert verdict["ok"] is False
    assert "mismatch" in verdict["error"]


def test_ledger_rejects_gap(tmp_path):
    path = tmp_path / "reports.jsonl"
    ledger = FluxLedger(str(path))
    a = ledger.append(build_report(make_problem(label="a"), solve(make_problem(label="a"))))
    ledger.append(build_report(make_problem(label="b", V=0.2),
                               solve(make_problem(label="b", V=0.2))))
    lines = path.read_text().splitlines()
    path.write_text(lines[1] + "\n")  # drop the first record
    verdict = ledger.verify()
    assert verdict["ok"] is False


def test_report_rejects_mismatched_problem(solved):
    p, r = solved
    other = make_problem(label="other")
    with pytest.raises(ReportError, match="does not belong"):
        build_report(other, r)
