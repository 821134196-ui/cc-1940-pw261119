import json
import math

import pytest
from fastapi.testclient import TestClient

from pnp_api import service
from pnp_api.service import ServiceState, compute_app, read_app


def payload(V=0.1, label="case", left=(10.0, 10.0), right=(10.0, 10.0)):
    return {
        "label": label,
        "species": [
            {"name": "Na", "charge": 1, "diffusivity_m2_s": 1e-9,
             "partition_segments": [{"x0": 0.0, "x1": 1.0, "coefficient": 1.0}]},
            {"name": "Cl", "charge": -1, "diffusivity_m2_s": 1e-9,
             "partition_segments": [{"x0": 0.0, "x1": 1.0, "coefficient": 0.2}]},
        ],
        "left": {"concentrations": {"Na": left[0], "Cl": left[1]}},
        "right": {"concentrations": {"Na": right[0], "Cl": right[1]},
                  "potential_v": V},
        "mesh": {"nodes": 801, "points_per_debye": 1.0},
    }


@pytest.fixture()
def client(tmp_path, monkeypatch):
    state = ServiceState(str(tmp_path / "reports.jsonl"), cache_size=16,
                         max_concurrency=2, queue_timeout_s=0.5)
    monkeypatch.setattr(service, "STATE", state)
    with TestClient(compute_app) as c:
        c.state = state
        yield c


@pytest.fixture()
def reader(tmp_path, monkeypatch):
    state = ServiceState(str(tmp_path / "reports.jsonl"), cache_size=16,
                         max_concurrency=2, queue_timeout_s=0.5)
    monkeypatch.setattr(service, "STATE", state)
    with TestClient(read_app) as c:
        c.state = state
        yield c


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_readyz(client):
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_solve_returns_auditable_report(client):
    r = client.post("/v1/solve", json=payload())
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["input_hash"]
    assert rep["document_sha256"] == service.document_hash(rep)
    assert len(rep["species"]) == 2
    assert rep["acceptance"]["all_passed"]["pass"] is True
    assert "X-Compute-Ms" in r.headers


def test_solve_is_persisted_and_readable(client):
    rep = client.post("/v1/solve", json=payload()).json()
    digest = rep["document_sha256"]
    got = client.get(f"/v1/reports/{digest}")
    assert got.status_code == 200
    assert got.json()["document_sha256"] == digest
    by_input = client.get(f"/v1/reports/by-input/{rep['input_hash']}")
    assert by_input.status_code == 200
    assert by_input.json()["document_sha256"] == digest


def test_deterministic_report_hash(client):
    a = client.post("/v1/solve", json=payload()).json()
    b = client.post("/v1/solve", json=payload()).json()
    # the result hash is stable; document hashes differ only by timestamp
    assert a["compute_sha256"] == b["compute_sha256"]
    assert a["document_sha256"] != b["document_sha256"]
    found = client.get(f"/v1/reports/by-compute/{a['compute_sha256']}")
    assert found.status_code == 200


def test_solve_rejects_bad_json(client):
    r = client.post("/v1/solve", content=b"{not json",
                    headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "bad_json"


def test_solve_rejects_invalid_problem(client):
    bad = payload()
    bad["species"][0]["diffusivity_m2_s"] = -1.0
    r = client.post("/v1/solve", json=bad)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_problem"


def test_persist_false_skips_ledger(client):
    rep = client.post("/v1/solve", json={**payload(), "persist": False}).json()
    assert client.state.ledger.records() == []
    # still retrievable from the in-process cache
    assert client.get(f"/v1/reports/{rep['document_sha256']}").status_code == 200


def test_compare_endpoint(client):
    body = {
        "base": payload(),
        "cases": [
            {"left": {"concentrations": {"Na": 10, "Cl": 10}},
             "right": {"concentrations": {"Na": 10, "Cl": 10}, "potential_v": 0.0},
             "label": "no bias"},
            {"left": {"concentrations": {"Na": 10, "Cl": 10}},
             "right": {"concentrations": {"Na": 10, "Cl": 10}, "potential_v": 0.2},
             "label": "0.2 V"},
        ],
    }
    r = client.post("/v1/compare", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["species_order"] == ["Na", "Cl"]
    assert [row["label"] for row in out["rows"]] == ["no bias", "0.2 V"]
    assert out["rows"][0]["applied_voltage_v"] == 0.0
    assert abs(out["rows"][1]["applied_voltage_v"]) == pytest.approx(0.2)
    # no bias -> zero flux; 0.2 V -> finite flux
    assert abs(out["rows"][0]["species"][0]["flux_mol_m2_s"]) < 1e-12
    assert abs(out["rows"][1]["species"][0]["flux_mol_m2_s"]) > 0.0


def test_compare_limits_cases(client):
    body = {"base": payload(), "cases": [{}] * 65}
    r = client.post("/v1/compare", json=body)
    assert r.status_code == 422


def test_csv_export(client):
    a = client.post("/v1/solve", json=payload(V=0.1, label="a")).json()
    b = client.post("/v1/solve", json=payload(V=0.2, label="b")).json()
    r = client.get("/v1/compare.csv",
                   params={"hashes": f"{a['document_sha256']},{b['document_sha256']}"})
    assert r.status_code == 200
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("label,voltage_v,Na_flux_mol_m2_s")
    assert len(lines) == 3
    assert lines[1].startswith("a,0.1")
    assert lines[2].startswith("b,0.2")


def test_missing_report_404(client):
    r = client.get("/v1/reports/" + "0" * 64)
    assert r.status_code == 404


def test_ledger_verify_endpoint(client):
    client.post("/v1/solve", json=payload())
    r = client.get("/v1/ledger/verify")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert r.json()["records"] == 1


def test_metrics(client):
    client.post("/v1/solve", json=payload())
    text = client.get("/metrics").text
    assert "pnp_compute_total 1" in text
    assert "pnp_cache_size" in text


# --------------------------------------------------------------------------- #
# Read service
# --------------------------------------------------------------------------- #

def test_read_service_serves_stored_report(tmp_path, monkeypatch):
    state = ServiceState(str(tmp_path / "reports.jsonl"))
    monkeypatch.setattr(service, "STATE", state)
    with TestClient(compute_app) as w:
        rep = w.post("/v1/solve", json=payload()).json()
    with TestClient(read_app) as rd:
        got = rd.get(f"/v1/reports/{rep['document_sha256']}")
        assert got.status_code == 200
        assert got.headers["etag"] == f'"{rep["document_sha256"]}"'
        assert got.json()["input_hash"] == rep["input_hash"]
        assert rd.get("/v1/reports").json()["total"] == 1


def test_read_health_and_ready(reader):
    assert reader.get("/healthz").json()["status"] == "ok"
    assert reader.get("/readyz").status_code == 200


def test_read_service_survives_ledger_error(tmp_path, monkeypatch):
    state = ServiceState(str(tmp_path / "reports.jsonl"))
    monkeypatch.setattr(service, "STATE", state)
    with TestClient(compute_app) as w:
        rep = w.post("/v1/solve", json=payload()).json()

    # Corrupt the ledger on disk; the in-memory cache must still serve.
    with open(state.ledger.path, "a", encoding="utf-8") as fh:
        fh.write("this is not json\n")

    with TestClient(read_app) as rd:
        got = rd.get(f"/v1/reports/{rep['document_sha256']}")
        assert got.status_code == 200
        assert got.json()["document_sha256"] == rep["document_sha256"]
        # readyz must report the unhealthy dependency rather than 200
        assert rd.get("/readyz").status_code == 503
        assert rd.get("/v1/ledger/verify").status_code == 503


def test_read_service_list_pagination(tmp_path, monkeypatch):
    state = ServiceState(str(tmp_path / "reports.jsonl"))
    monkeypatch.setattr(service, "STATE", state)
    with TestClient(compute_app) as w:
        for k in range(5):
            w.post("/v1/solve", json=payload(V=0.01 * k, label=f"c{k}"))
    with TestClient(read_app) as rd:
        page = rd.get("/v1/reports", params={"limit": 2, "offset": 1}).json()
        assert page["total"] == 5
        assert [it["label"] for it in page["items"]] == ["c1", "c2"]


def test_busy_returns_503(monkeypatch, tmp_path):
    state = ServiceState(str(tmp_path / "r.jsonl"), max_concurrency=1,
                         queue_timeout_s=0.0)
    monkeypatch.setattr(service, "STATE", state)
    state._sem.acquire()  # occupy the only slot
    try:
        with TestClient(compute_app) as c:
            r = c.post("/v1/solve", json=payload())
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "busy"
    finally:
        state._sem.release()
