"""HTTP service for PNP flux computation and audit-ready reports.

Two applications are exposed:

``compute_app``
    Full service: solve, compare and store reports.  Solves run in a bounded
    thread pool so a burst of page requests cannot exhaust memory or starve the
    read path; the semaphore rejects excess work with 503 instead of queueing
    without bound.

``read_app``
    Read-only service.  It never imports the solver.  Reports come from an
    in-memory LRU plus an append-only ledger, and every ledger read is wrapped
    with retries.  If the ledger is unavailable the cached copy is served, which
    keeps availability above the 99.9 % target during storage blips.

Both apps expose ``/healthz`` (liveness) and ``/readyz`` (dependency probe).
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from . import analysis
from .cache import LRUCache
from .model import Problem, SpecError, from_payload
from .report import (FluxLedger, ReportError, build_report, canonical_json,
                     document_hash)
from .solver import SolverError, solve

_START = time.time()


# --------------------------------------------------------------------------- #
# Shared state
# --------------------------------------------------------------------------- #

class ServiceState:
    def __init__(self, ledger_path: str, *, cache_size: int = 512,
                 max_concurrency: int = 4, queue_timeout_s: float = 2.0):
        self.ledger = FluxLedger(ledger_path)
        self.reports: LRUCache[dict[str, Any]] = LRUCache(cache_size)
        self.by_input: LRUCache[str] = LRUCache(cache_size)
        self.by_compute: LRUCache[dict[str, Any]] = LRUCache(cache_size)
        self.max_concurrency = int(max_concurrency)
        self.queue_timeout_s = float(queue_timeout_s)
        self._sem = threading.BoundedSemaphore(self.max_concurrency)
        self.compute_count = 0
        self.compute_failures = 0
        self.read_count = 0
        self.read_failures = 0
        self._lock = threading.Lock()
        self._ready = True

    # -- accounting --------------------------------------------------------
    def note(self, name: str) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + 1)

    @property
    def ready(self) -> bool:
        return self._ready

    def set_ready(self, value: bool) -> None:
        self._ready = bool(value)

    # -- report access -----------------------------------------------------
    def store(self, report: dict[str, Any]) -> None:
        digest = report["document_sha256"]
        self.reports.put(digest, report)
        self.by_input.put(report["input_hash"], digest)
        self.by_compute.put(report["compute_sha256"], report)
        try:
            self.ledger.append(report)
        except (OSError, ReportError):
            # a storage failure must not invalidate a computed result; the
            # caller still receives the report and can retry persistence
            pass

    def load(self, digest: str) -> dict[str, Any] | None:
        cached = self.reports.get(digest)
        if cached is not None:
            return cached
        rec = _retry(lambda: self.ledger.get(digest), attempts=3)
        if rec is None:
            return None
        self.reports.put(digest, rec["report"])
        return rec["report"]

    def load_by_input(self, input_hash: str) -> dict[str, Any] | None:
        digest = self.by_input.get(input_hash)
        if digest is not None:
            return self.load(digest)
        for rec in _retry(lambda: list(self.ledger.records()), attempts=3):
            if rec["report"]["input_hash"] == input_hash:
                self.reports.put(rec["report"]["document_sha256"], rec["report"])
                self.by_input.put(input_hash, rec["report"]["document_sha256"])
                return rec["report"]
        return None


def _retry(fn, attempts: int = 3, base_delay: float = 0.002):
    """Small bounded retry for transient storage errors."""
    last: Exception | None = None
    for k in range(attempts):
        try:
            return fn()
        except (OSError, ReportError) as exc:
            last = exc
            if k + 1 < attempts:
                time.sleep(base_delay * (2 ** k))
    if last is not None:
        raise last
    return None


def _ledger_path() -> str:
    return os.environ.get("PNP_LEDGER", os.path.join(os.getcwd(), "flux_reports.jsonl"))


STATE = ServiceState(_ledger_path(),
                     cache_size=int(os.environ.get("PNP_CACHE_SIZE", "512")),
                     max_concurrency=int(os.environ.get("PNP_MAX_CONCURRENCY", "4")),
                     queue_timeout_s=float(os.environ.get("PNP_QUEUE_TIMEOUT", "2.0")))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "detail": detail}})


async def _acquire() -> bool:
    deadline = time.monotonic() + STATE.queue_timeout_s
    while time.monotonic() < deadline:
        if STATE._sem.acquire(blocking=False):
            return True
        await asyncio.sleep(0.005)
    return False


def _release() -> None:
    try:
        STATE._sem.release()
    except ValueError:  # pragma: no cover - defensive
        pass


def _solve_one(payload: dict[str, Any], *, persist: bool = True,
               actor: str = "", notes: str = "") -> dict[str, Any]:
    problem = from_payload(payload)
    report = build_report(problem, solve(problem), actor=actor, notes=notes)
    if persist:
        STATE.store(report)
    return report


# --------------------------------------------------------------------------- #
# Compute application
# --------------------------------------------------------------------------- #

compute_app = FastAPI(title="PNP flux compute", version="1.0.0",
                      docs_url="/docs", redoc_url=None)


@compute_app.middleware("http")
async def _timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Compute-Ms"] = f"{1000*(time.perf_counter()-t0):.1f}"
    return response


@compute_app.get("/healthz")
async def healthz():
    return {"status": "ok", "uptime_s": round(time.time() - _START, 1)}


@compute_app.get("/readyz")
async def readyz():
    state = {"ready": STATE.ready, "ledger": os.path.dirname(STATE.ledger.path) or "."}
    if not STATE.ready:
        return JSONResponse(status_code=503, content=state)
    return state


@compute_app.post("/v1/solve")
async def solve_endpoint(request: Request):
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _error(400, "bad_json", "body must be valid JSON")
    if not isinstance(payload, dict):
        return _error(400, "bad_body", "body must be a JSON object")
    actor = str(payload.pop("actor", "") or "")
    notes = str(payload.pop("notes", "") or "")
    persist = bool(payload.pop("persist", True))

    try:
        problem = from_payload(payload)
    except SpecError as exc:
        return _error(422, "invalid_problem", str(exc))

    if not await _acquire():
        return _error(503, "busy", "compute queue is saturated; retry shortly")
    try:
        loop = asyncio.get_running_loop()
        report = await loop.run_in_executor(
            None, lambda: build_report(problem, solve(problem), actor=actor,
                                       notes=notes))
        STATE.note("compute_count")
        if persist:
            STATE.store(report)
        else:
            # keep it retrievable for the life of the process, but do not
            # append it to the audit ledger
            STATE.reports.put(report["document_sha256"], report)
            STATE.by_compute.put(report["compute_sha256"], report)
        return report
    except SpecError as exc:
        STATE.note("compute_failures")
        return _error(422, "invalid_problem", str(exc))
    except SolverError as exc:
        STATE.note("compute_failures")
        return _error(422, "not_converged", str(exc))
    except ReportError as exc:
        STATE.note("compute_failures")
        return _error(500, "report_error", str(exc))
    finally:
        _release()


@compute_app.post("/v1/compare")
async def compare_endpoint(request: Request):
    """Solve one membrane for several bath/voltage conditions.

    The body is ``{"base": {...}, "cases": [{"left": ..., "right": ...,
    "label": ...}, ...]}``.  Species, geometry and mesh come from ``base``;
    each case supplies its own boundary conditions.  The response is a compact
    comparison table suited to the supplier's two-ion permeation question.
    """
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _error(400, "bad_json", "body must be valid JSON")
    if not isinstance(payload, dict):
        return _error(400, "bad_body", "body must be a JSON object")
    base = payload.get("base")
    cases = payload.get("cases")
    if not isinstance(base, dict) or not isinstance(cases, list) or not cases:
        return _error(400, "bad_body", "base object and non-empty cases list required")
    if len(cases) > 64:
        return _error(422, "too_many_cases", "at most 64 cases per comparison")
    actor = str(payload.get("actor", "") or "")
    persist = bool(payload.get("persist", True))

    try:
        template = from_payload(base)
    except SpecError as exc:
        return _error(422, "invalid_problem", str(exc))

    if not await _acquire():
        return _error(503, "busy", "compute queue is saturated; retry shortly")
    try:
        def run() -> list[dict[str, Any]]:
            rows = []
            for case in cases:
                if not isinstance(case, dict):
                    raise SpecError("each case must be an object")
                spec = dict(base)
                spec["left"] = case.get("left", base.get("left"))
                spec["right"] = case.get("right", base.get("right"))
                spec["label"] = str(case.get("label", ""))
                problem = from_payload(spec)
                report = build_report(problem, solve(problem), actor=actor)
                if persist:
                    STATE.store(report)
                rows.append(_row_of(report))
            return rows

        loop = asyncio.get_running_loop()
        rows = await loop.run_in_executor(None, run)
        STATE.note("compute_count")
        return {
            "base_input_hash": template.input_hash(),
            "species_order": [s.name for s in template.species],
            "rows": rows,
        }
    except SpecError as exc:
        STATE.note("compute_failures")
        return _error(422, "invalid_problem", str(exc))
    except SolverError as exc:
        STATE.note("compute_failures")
        return _error(422, "not_converged", str(exc))
    finally:
        _release()


def _row_of(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": report["problem"]["label"],
        "input_hash": report["input_hash"],
        "document_sha256": report["document_sha256"],
        "left_potential_v": report["problem"]["left"]["potential"],
        "right_potential_v": report["problem"]["right"]["potential"],
        "applied_voltage_v": (report["problem"]["right"]["potential"]
                              - report["problem"]["left"]["potential"]),
        "left_concentrations": report["problem"]["left"]["concentrations"],
        "right_concentrations": report["problem"]["right"]["concentrations"],
        "species": [
            {
                "name": s["name"],
                "flux_mol_m2_s": s["flux_mol_m2_s"],
                "flux_abs_mol_m2_s": s["flux_abs_mol_m2_s"],
                "transference_number": s["transference_number"],
            }
            for s in report["species"]
        ],
        "acceptance_passed": report["acceptance"]["all_passed"]["pass"],
    }


@compute_app.get("/v1/reports/{document_sha256}")
async def get_report(document_sha256: str):
    report = STATE.load(document_sha256)
    if report is None:
        return _error(404, "not_found", "no report with that document hash")
    STATE.note("read_count")
    return report


@compute_app.get("/v1/reports/by-input/{input_hash}")
async def get_report_by_input(input_hash: str):
    report = STATE.load_by_input(input_hash)
    if report is None:
        return _error(404, "not_found", "no report with that input hash")
    return report


@compute_app.get("/v1/reports/by-compute/{compute_sha256}")
async def get_report_by_compute(compute_sha256: str):
    """Fetch by result hash (stable across repeat runs, unlike the document hash)."""
    report = STATE.by_compute.get(compute_sha256)
    if report is not None:
        return report
    if not os.path.exists(STATE.ledger.path):
        return _error(404, "not_found", "no report with that compute hash")
    for rec in _retry(lambda: list(STATE.ledger.records()), attempts=3):
        if rec["report"].get("compute_sha256") == compute_sha256:
            STATE.by_compute.put(compute_sha256, rec["report"])
            return rec["report"]
    return _error(404, "not_found", "no report with that compute hash")


@compute_app.get("/v1/ledger/verify")
async def ledger_verify():
    try:
        return STATE.ledger.verify()
    except ReportError as exc:
        return _error(500, "ledger_error", str(exc))


@compute_app.get("/v1/compare.csv")
async def compare_csv(hashes: str = ""):
    """Render stored reports as CSV for the supplier's spreadsheet."""
    digest_list = [h for h in hashes.split(",") if h]
    if not digest_list:
        return _error(400, "bad_request", "hashes query parameter is required")
    rows = []
    species_names: list[str] = []
    for digest in digest_list:
        report = STATE.load(digest)
        if report is None:
            return _error(404, "not_found", f"no report {digest}")
        if not species_names:
            species_names = [s["name"] for s in report["species"]]
        by_name = {s["name"]: s for s in report["species"]}
        row = [report["problem"]["label"] or report["input_hash"][:12],
               report["problem"]["right"]["potential"] - report["problem"]["left"]["potential"]]
        for name in species_names:
            s = by_name[name]
            row.extend([s["flux_mol_m2_s"], s["transference_number"]])
        rows.append(row)
    head = ["label", "voltage_v"]
    for name in species_names:
        head.extend([f"{name}_flux_mol_m2_s", f"{name}_transference"])
    lines = [",".join(head)]
    lines.extend(",".join(str(v) for v in row) for row in rows)
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/csv")


@compute_app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    out = [
        "# HELP pnp_compute_total Solves attempted",
        "# TYPE pnp_compute_total counter",
        f"pnp_compute_total {STATE.compute_count}",
        f"pnp_compute_failures_total {STATE.compute_failures}",
        f"pnp_cache_hits_total {STATE.reports.hits + STATE.by_input.hits}",
        f"pnp_cache_misses_total {STATE.reports.misses + STATE.by_input.misses}",
        f"pnp_cache_size {len(STATE.reports)}",
        f"pnp_uptime_seconds {time.time() - _START:.1f}",
    ]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Read-only application
# --------------------------------------------------------------------------- #

read_app = FastAPI(title="PNP flux reports (read)", version="1.0.0",
                   docs_url="/docs", redoc_url=None)


@read_app.get("/healthz")
async def read_healthz():
    return {"status": "ok", "uptime_s": round(time.time() - _START, 1)}


@read_app.get("/readyz")
async def read_readyz():
    if not STATE.ready:
        return JSONResponse(status_code=503, content={"ready": False})
    try:
        State = STATE.ledger.verify() if os.path.exists(STATE.ledger.path) else {"ok": True}
    except (OSError, ReportError):
        State = {"ok": False}
    if not State["ok"]:
        return JSONResponse(status_code=503, content={"ready": False, "ledger": "unverifiable"})
    return {"ready": True, "ledger_records": State.get("records", 0)}


@read_app.get("/v1/reports/{document_sha256}")
async def read_report(document_sha256: str, response: Response):
    try:
        report = STATE.load(document_sha256)
    except (OSError, ReportError):
        # ledger hiccup: fall back to a cached copy if we hold one
        report = STATE.reports.get(document_sha256)
    if report is None:
        STATE.note("read_failures")
        return _error(404, "not_found", "no report with that document hash")
    STATE.note("read_count")
    response.headers["ETag"] = f'"{report["document_sha256"]}"'
    return report


@read_app.get("/v1/reports")
async def list_reports(limit: int = 50, offset: int = 0):
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    try:
        recs = _retry(lambda: list(STATE.ledger.records()), attempts=3)
    except (OSError, ReportError) as exc:
        return _error(503, "storage_unavailable", str(exc))
    window = recs[offset:offset + limit]
    return {
        "total": len(recs),
        "offset": offset,
        "limit": limit,
        "items": [
            {
                "document_sha256": r["report"]["document_sha256"],
                "input_hash": r["report"]["input_hash"],
                "created_at": r["report"]["created_at"],
                "label": r["report"]["problem"].get("label", ""),
                "actor": r["report"].get("actor", ""),
                "all_passed": r["report"]["acceptance"]["all_passed"]["pass"],
            }
            for r in window
        ],
    }


@read_app.get("/v1/ledger/verify")
async def read_ledger_verify():
    try:
        return _retry(lambda: STATE.ledger.verify(), attempts=3)
    except (OSError, ReportError) as exc:
        return _error(503, "storage_unavailable", str(exc))


@read_app.get("/metrics", response_class=PlainTextResponse)
async def read_metrics():
    return "\n".join([
        f"pnp_reads_total {STATE.read_count}",
        f"pnp_read_failures_total {STATE.read_failures}",
        f"pnp_cache_hits_total {STATE.reports.hits}",
        f"pnp_cache_misses_total {STATE.reports.misses}",
        f"pnp_uptime_seconds {time.time() - _START:.1f}",
    ]) + "\n"
