"""Availability probe for the read service.

    python scripts/availability.py --url http://127.0.0.1:8001 \
        --seconds 60 --rate 20 --target 0.999

Drives the read endpoints (``/readyz`` and a stored report) at a fixed rate,
optionally while a fault is injected, and reports the fraction of successful
responses.  ``--require-kill`` is interpolated as a boolean switch in the
provided server start-up, so the same script can measure a scenario where the
compute process dies but the read service keeps serving from its ledger and L1
cache.

Exit code is 0 when the measured availability meets ``--target``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--rate", type=float, default=20.0, help="requests per second")
    ap.add_argument("--target", type=float, default=0.999)
    ap.add_argument("--report-hash", help="also fetch this report each round")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    interval = 1.0 / args.rate
    deadline = time.monotonic() + args.seconds
    ok = total = 0
    latencies: list[float] = []
    errors: dict[str, int] = {}

    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            started = time.perf_counter()
            try:
                r = client.get(f"{args.url}/readyz")
                good = r.status_code == 200
                if good and args.report_hash:
                    rr = client.get(f"{args.url}/v1/reports/{args.report_hash}")
                    good = rr.status_code == 200 and rr.json().get(
                        "document_sha256") == args.report_hash
                if not good:
                    errors[f"http_{r.status_code}"] = errors.get(f"http_{r.status_code}", 0) + 1
            except httpx.HTTPError as exc:
                good = False
                key = type(exc).__name__
                errors[key] = errors.get(key, 0) + 1
            total += 1
            ok += int(good)
            latencies.append(time.perf_counter() - started)
            sleep = interval - (time.perf_counter() - started)
            if sleep > 0:
                time.sleep(sleep)

    availability = ok / total if total else 0.0
    s = sorted(latencies)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))] * 1000.0 if s else 0.0
    out = {
        "requests": total,
        "ok": ok,
        "availability": availability,
        "target": args.target,
        "p95_ms": p95,
        "errors": errors,
        "passed": availability >= args.target,
    }
    print(json.dumps(out, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
