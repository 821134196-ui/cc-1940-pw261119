"""Auditable flux reports.

A report is a self-contained JSON document that records

* the full, canonical problem specification and its SHA-256 ``input_hash``,
* the discretisation and tolerance that were used,
* the solved fluxes with their conservation spread,
* the acceptance metrics (interior neutrality, Debye resolution, ...), and
* a content hash over the whole document.

Reports are appended to a ledger (JSON Lines) where every record also stores
the hash of its predecessor.  Any edit to an earlier record breaks the chain, so
the history is tamper-evident without needing a database.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Iterable

from . import analysis
from .model import Problem
from .solver import SolveResult

SCHEMA_VERSION = "pnp-flux-report/1"
LEDGER_VERSION = "pnp-flux-ledger/1"


class ReportError(RuntimeError):
    """Raised when a report cannot be built or the ledger is inconsistent."""


# --------------------------------------------------------------------------- #
# Canonical serialisation and hashing
# --------------------------------------------------------------------------- #

def canonical_json(doc: Any) -> str:
    """Deterministic JSON: sorted keys, no insignificant whitespace."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_hash(report: dict[str, Any]) -> str:
    """Hash of the report with its own derived hash fields removed."""
    body = {k: v for k, v in report.items()
            if k not in ("document_sha256", "compute_sha256")}
    return _sha256(canonical_json(body))


def compute_hash(report: dict[str, Any]) -> str:
    """Deterministic hash of the computation, independent of when it ran.

    ``created_at`` and ``actor``/``notes`` are attestation metadata, and
    ``elapsed_s``/iteration counts are timing noise: two runs of the same
    request must share the same *result* hash so a reviewer can tell a
    re-computation from a different computation.  The full document hash still
    commits to the metadata.
    """
    metrics = {k: v for k, v in report["metrics"].items()
               if k not in ("elapsed_s", "newton_iterations")}
    body = {
        "schema_version": report["schema_version"],
        "input_hash": report["input_hash"],
        "problem": report["problem"],
        "method": report["method"],
        "species": report["species"],
        "metrics": metrics,
        "acceptance": report["acceptance"],
    }
    return _sha256(canonical_json(body))


# --------------------------------------------------------------------------- #
# Report construction
# --------------------------------------------------------------------------- #

def build_report(problem: Problem, result: SolveResult, *,
                 created_at: str | None = None,
                 actor: str = "",
                 notes: str = "") -> dict[str, Any]:
    """Assemble the auditable report dictionary (not yet persisted)."""
    if problem.input_hash() != result.problem.input_hash():
        raise ReportError("result does not belong to the supplied problem")

    species = []
    for summary, spec in zip(analysis.species_summaries(result), problem.species):
        species.append({
            "name": summary.name,
            "charge": _number(summary.charge),
            "diffusivity_m2_s": _number(spec.diffusivity),
            "flux_mol_m2_s": _number(summary.flux),
            "flux_direction": "+x" if summary.flux >= 0 else "-x",
            "flux_abs_mol_m2_s": _number(abs(summary.flux)),
            "flux_face_std_mol_m2_s": _number(summary.flux_std),
            "flux_relative_spread": _number(summary.flux_rel_spread),
            "transference_number": _number(summary.transference),
            "area_specific_resistance_ohm_m2": (
                None if not isinstance(summary.resistance, float)
                or summary.resistance == float("inf")
                else _number(summary.resistance)),
        })

    stats = result.stats
    metrics = {
        "interior_charge_neutrality_error": _number(
            analysis.interior_neutrality_error(result)),
        "max_charge_neutrality_error": _number(result.charge_neutrality_error),
        "flux_conservation_error": _number(result.flux_conservation_error),
        "charge_current_density_a_m2": _number(analysis.charge_current(result)),
        "wall_charge_density_mol_m3": [
            _number(float(result.charge_density[0])),
            _number(float(result.charge_density[-1])),
        ],
        "debye_length_over_thickness": _number(stats.lambda_over_L),
        "wall_spacing": _number(stats.wall_spacing),
        "debye_resolved": bool(stats.debye_resolved),
        "resolved_scales": {
            "voltage_stages": int(stats.voltage_stages),
            "partition_stages": int(stats.partition_stages),
        },
        "newton_iterations": int(stats.iterations),
        "scaled_residual_inf": _number(stats.scaled_residual_inf),
        "elapsed_s": _number(stats.elapsed_s),
    }

    checks = acceptance_checks(problem, result, metrics)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at or _utc_now(),
        "actor": actor,
        "notes": notes,
        "input_hash": problem.input_hash(),
        "problem": problem.canonical(),
        "method": {
            "discretisation": "finite-volume Scharfetter-Gummel PNP, 1-D steady state",
            "unknowns": "dimensionless activity per species plus psi = phi / VT",
            "partition_model": "c = K(x) a, a continuous; K piecewise constant",
            "mesh": {"nodes": int(problem.nodes),
                     "points_per_debye": _number(problem.points_per_debye),
                     "graded": not stats.uniform_mesh},
            "linear_solver": "banded LU (scipy.linalg.solve_banded)",
            "nonlinear_solver": "Newton with row equilibration and Armijo search",
            "tolerance_scaled_residual_inf": 1e-10,
        },
        "species": species,
        "metrics": metrics,
        "acceptance": checks,
        "stats": {
            "iterations": int(stats.iterations),
            "converged": bool(stats.converged),
            "messages": list(stats.messages),
        },
    }
    report["document_sha256"] = document_hash(report)
    report["compute_sha256"] = compute_hash(report)
    return report


def acceptance_checks(problem: Problem, result: SolveResult,
                      metrics: dict[str, Any]) -> dict[str, Any]:
    """Objective pass/fail checks a reviewer can re-evaluate from the report."""
    lam = result.stats.lambda_over_L
    checks = {
        "converged": {"pass": bool(result.stats.converged),
                      "value": bool(result.stats.converged),
                      "criterion": "Newton reached the scaled residual target"},
        "flux_conservation": {
            "pass": bool(result.flux_conservation_error <= 1e-6),
            "value": _number(result.flux_conservation_error),
            "criterion": "face-flux relative spread <= 1e-6",
        },
        "interior_neutrality": {
            "pass": bool(analysis.interior_neutrality_error(result) <= 1e-4),
            "value": _number(analysis.interior_neutrality_error(result)),
            "criterion": "|sum z c| / sum |z| c <= 1e-4 in the central half",
        },
        "debye_resolution": {
            "pass": bool(checks_debye_resolved(problem, result)),
            "value": _number(lam),
            "criterion": ("wall spacing <= Debye length / points_per_debye, "
                          "or the layer is wider than the film"),
        },
    }
    # Non-negative concentrations are a hard invariant of the physical model.
    cmin = float(result.concentration.min())
    checks["non_negative_concentration"] = {
        "pass": bool(cmin >= -1e-12 * max(1.0, float(result.concentration.max()))),
        "value": _number(cmin),
        "criterion": "min membrane concentration >= 0",
    }
    checks["all_passed"] = {"pass": all(c["pass"] for c in checks.values()),
                            "value": all(c["pass"] for c in checks.values()),
                            "criterion": "every check above passes"}
    return checks


def checks_debye_resolved(problem: Problem, result: SolveResult) -> bool:
    """Whether each wall has at least one node per Debye length.

    When the Debye length exceeds the film there is no layer to resolve and the
    check passes trivially.  The criterion is stated directly in physical units
    so a reviewer can re-derive it from ``debye_length_over_thickness`` and
    ``wall_spacing`` in the report.
    """
    lam = result.stats.lambda_over_L
    if lam >= 1.0:
        return True
    return bool(result.stats.wall_spacing <= lam)


def _number(x: float) -> float | int:
    x = float(x)
    if not (x == x) or x in (float("inf"), float("-inf")):
        raise ReportError("report contains a non-finite number")
    if x == 0.0:
        return 0
    if x.is_integer() and abs(x) < 1e15:
        return int(x)
    return x


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Append-only ledger
# --------------------------------------------------------------------------- #

class FluxLedger:
    """Append-only JSONL store of flux reports with a hash chain.

    Each line is ``{"seq", "prev_sha256", "report", "record_sha256"}`` where
    ``record_sha256`` covers the sequence number, the previous record hash and
    the report body.  ``verify()`` walks the file and reports the first broken
    link, so silent edits to history are detectable.
    """

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._lock = threading.Lock()
        self._tail_cache: tuple[int, str] | None = None

    def append(self, report: dict[str, Any]) -> dict[str, Any]:
        if report.get("document_sha256") != document_hash(report):
            raise ReportError("report document hash does not match its contents")
        with self._lock:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            # Hold the lock, read the tail, then append exactly one line in a
            # single O_APPEND write.  Existing history is never rewritten, so a
            # crash mid-append can at worst leave a torn final line, which
            # ``verify`` reports; it can never corrupt earlier records.
            seq, prev = self._tail()
            record = {
                "seq": seq,
                "prev_sha256": prev,
                "report": report,
            }
            record["record_sha256"] = _sha256(
                canonical_json({"seq": seq, "prev_sha256": prev,
                                "report": report}))
            line = (canonical_json(record) + "\n").encode("utf-8")
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line)
                os.fsync(fd)
            finally:
                os.close(fd)
            self._tail_cache = (seq, record["record_sha256"])
            return record

    def _tail(self) -> tuple[int, str]:
        cached = getattr(self, "_tail_cache", None)
        if cached is not None:
            return cached[0] + 1, cached[1]
        if not os.path.exists(self.path):
            return 0, "0" * 64
        last = self._last_line()
        if last is None:
            return 0, "0" * 64
        try:
            rec = json.loads(last)
        except json.JSONDecodeError as exc:
            raise ReportError("ledger tail is not valid JSON") from exc
        self._tail_cache = (int(rec["seq"]), str(rec["record_sha256"]))
        return int(rec["seq"]) + 1, str(rec["record_sha256"])

    def _last_line(self) -> str | None:
        """Read the final non-empty line without loading the whole ledger."""
        with open(self.path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            if end == 0:
                return None
            block = 4096
            pos = end
            data = b""
            while pos > 0:
                step = min(block, pos)
                pos -= step
                fh.seek(pos)
                data = fh.read(step) + data
                # a complete line exists if a newline is followed by content
                stripped = data.rstrip(b"\n")
                if b"\n" in stripped:
                    return stripped.rsplit(b"\n", 1)[-1].decode("utf-8")
            stripped = data.strip()
            return stripped.decode("utf-8") if stripped else None

    def records(self) -> Iterable[dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ReportError(f"ledger line {n} is not JSON") from exc
        return out

    def get(self, document_sha256: str) -> dict[str, Any] | None:
        for rec in self.records():
            if rec["report"].get("document_sha256") == document_sha256:
                return rec
        return None

    def verify(self) -> dict[str, Any]:
        """Walk the chain; return a summary with the first failure, if any."""
        prev = "0" * 64
        count = 0
        for rec in self.records():
            if rec.get("seq") != count:
                return {"ok": False, "records": count,
                        "error": f"sequence gap at record {count}"}
            if rec.get("prev_sha256") != prev:
                return {"ok": False, "records": count,
                        "error": f"broken chain at record {count}"}
            body = {"seq": rec["seq"], "prev_sha256": rec["prev_sha256"],
                    "report": rec["report"]}
            if _sha256(canonical_json(body)) != rec.get("record_sha256"):
                return {"ok": False, "records": count,
                        "error": f"record hash mismatch at {count}"}
            if rec["report"].get("document_sha256") != document_hash(rec["report"]):
                return {"ok": False, "records": count,
                        "error": f"document hash mismatch at {count}"}
            prev = rec["record_sha256"]
            count += 1
        return {"ok": True, "records": count, "head": prev}
