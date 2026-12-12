"""Command line entry points.

    python -m pnp_api serve  --ledger reports.jsonl --host 127.0.0.1 --port 8000
    python -m pnp_api read   --ledger reports.jsonl --host 127.0.0.1 --port 8001
    python -m pnp_api solve  problem.json [--out report.json]
    python -m pnp_api verify --ledger reports.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

from .model import SpecError, from_payload
from .report import FluxLedger, ReportError, build_report, canonical_json
from .solver import SolverError, solve


def _serve(args: argparse.Namespace) -> int:
    import uvicorn
    from . import service
    service.STATE = service.ServiceState(
        args.ledger,
        cache_size=args.cache_size,
        max_concurrency=args.concurrency,
        queue_timeout_s=args.queue_timeout,
    )
    app = service.compute_app if args.mode == "serve" else service.read_app
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _solve(args: argparse.Namespace) -> int:
    with open(args.problem, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    try:
        problem = from_payload(payload)
        report = build_report(problem, solve(problem),
                              actor=payload.get("actor", ""),
                              notes=payload.get("notes", ""))
    except (SpecError, SolverError, ReportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = canonical_json(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    if args.ledger:
        FluxLedger(args.ledger).append(report)
    return 0


def _verify(args: argparse.Namespace) -> int:
    result = FluxLedger(args.ledger).verify()
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pnp_api", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for mode in ("serve", "read"):
        p = sub.add_parser(mode, help=f"run the {mode} HTTP service")
        p.add_argument("--ledger", required=True)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000 if mode == "serve" else 8001)
        p.add_argument("--cache-size", type=int, default=512)
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--queue-timeout", type=float, default=2.0)
        p.add_argument("--log-level", default="info")
        p.set_defaults(func=_serve, mode=mode)

    p = sub.add_parser("solve", help="solve one problem from JSON")
    p.add_argument("problem")
    p.add_argument("--out")
    p.add_argument("--ledger")
    p.set_defaults(func=_solve, mode="solve")

    p = sub.add_parser("verify", help="verify the report ledger hash chain")
    p.add_argument("--ledger", required=True)
    p.set_defaults(func=_verify, mode="verify")

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
