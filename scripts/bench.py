"""Benchmark the two hard resource targets for the PNP API.

    python scripts/bench.py --memory-nodes 100000 --memory-budget-mib 480 \
                            --latency-nodes 4001 --latency-budget-ms 300 \
                            --url http://127.0.0.1:8000/v1/solve --samples 25

Targets (from the acceptance brief):

* **Transient memory**: peak incremental resident memory of a single *100 000
  node* solve must stay at or below **480 MiB**.
* **Page latency**: p95 wall time of one page-scale compute call (default
  4 001 nodes) must stay at or below **300 ms**.

The memory probe runs the solve in a *separate* child process so interpreter
and import overhead is not charged to the solver, and samples
``/proc/self/status`` ``VmHWM`` (peak RSS) inside that child.  Exit code is 0
only when every target is met.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

MIB = 1024.0 * 1024.0


def _child_solve(nodes: int, ppd: float, voltage: float, repeats: int) -> dict:
    from pnp_api import Problem, Segment, Side, Species, solve

    species = (
        Species("Na", 1.0, 1.0e-9, (Segment(0.0, 1.0, 1.0),)),
        Species("Cl", -1.0, 1.0e-9, (Segment(0.0, 1.0, 0.1),)),
    )
    problem = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), voltage),
                      nodes=nodes, points_per_debye=ppd)

    def status(field: str) -> float:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(field):
                    return float(line.split()[1]) * 1024.0
        return 0.0

    baseline = status("VmRSS:")
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        solve(problem)
        timings.append(time.perf_counter() - t0)
    peak = status("VmHWM:")
    return {
        "nodes": nodes,
        "baseline_rss_mib": baseline / MIB,
        "peak_rss_mib": peak / MIB,
        "incremental_mib": (peak - baseline) / MIB,
        "times_s": timings,
    }


def _child_api_latency(url: str, body: dict, samples: int) -> dict:
    import httpx
    times = []
    with httpx.Client(timeout=30.0) as client:
        for _ in range(samples):
            t0 = time.perf_counter()
            r = client.post(url, json=body)
            r.raise_for_status()
            times.append(time.perf_counter() - t0)
    return {"times_s": times}


def _p95(values: list[float]) -> float:
    s = sorted(values)
    if not s:
        return float("nan")
    k = max(0, min(len(s) - 1, int(round(0.95 * (len(s) - 1)))))
    return s[k]


def run_memory(nodes: int, ppd: float, voltage: float, repeats: int) -> dict:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    code = (
        "import json,sys;"
        "sys.path[:0] = [%r, %r];"
        "from bench import _child_solve;"
        "print(json.dumps(_child_solve(%d,%r,%r,%d)))"
        % (root, here, nodes, ppd, voltage, repeats)
    )
    # ``-I`` isolates the child from PYTHONPATH/site injection; the paths above
    # are the only ones it can import from.
    out = subprocess.run([sys.executable, "-I", "-c", code],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--memory-nodes", type=int, default=100_000)
    ap.add_argument("--latency-nodes", type=int, default=4_001)
    ap.add_argument("--points-per-debye", type=float, default=0.5)
    ap.add_argument("--voltage", type=float, default=0.2)
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--memory-budget-mib", type=float, default=480.0)
    ap.add_argument("--latency-budget-ms", type=float, default=300.0)
    ap.add_argument("--url", help="also measure HTTP latency against this /v1/solve")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    ok = True
    report: dict = {}

    mem = run_memory(args.memory_nodes, args.points_per_debye, args.voltage, 2)
    report["memory"] = mem
    used = max(mem["incremental_mib"], mem["peak_rss_mib"])
    mem_ok = used <= args.memory_budget_mib
    ok = ok and mem_ok
    print(f"memory @ {args.memory_nodes} nodes: baseline {mem['baseline_rss_mib']:.0f} MiB, "
          f"peak {mem['peak_rss_mib']:.0f} MiB, incremental {mem['incremental_mib']:.0f} MiB "
          f"(budget {args.memory_budget_mib:.0f} MiB) -> {'PASS' if mem_ok else 'FAIL'}")

    lat_run = run_memory(args.latency_nodes, args.points_per_debye, args.voltage,
                         args.samples)
    times = lat_run["times_s"]
    lat = _p95(times) * 1000.0
    report["solve_latency_ms"] = {"nodes": args.latency_nodes,
                                  "p50": statistics.median(times) * 1000.0,
                                  "p95": lat, "samples": len(times)}
    solve_ok = lat <= args.latency_budget_ms
    ok = ok and solve_ok
    print(f"in-process solve @ {args.latency_nodes} nodes: "
          f"p50 {statistics.median(times)*1000:.0f} ms, p95 {lat:.0f} ms "
          f"(budget {args.latency_budget_ms:.0f} ms) -> "
          f"{'PASS' if solve_ok else 'FAIL'}")

    if args.url:
        from pnp_api import Problem, Segment, Side, Species
        species = (
            Species("Na", 1.0, 1.0e-9, (Segment(0.0, 1.0, 1.0),)),
            Species("Cl", -1.0, 1.0e-9, (Segment(0.0, 1.0, 0.1),)),
        )
        body = {
            "species": [
                {"name": s.name, "charge": s.charge, "diffusivity_m2_s": s.diffusivity,
                 "partition_segments": [{"x0": 0.0, "x1": 1.0,
                                         "coefficient": s.segments[0].coefficient}]}
                for s in species
            ],
            "left": {"concentrations": [10.0, 10.0]},
            "right": {"concentrations": [10.0, 10.0], "potential_v": args.voltage},
            "mesh": {"nodes": args.latency_nodes, "points_per_debye": 1.0},
            "persist": False,
        }
        api = _child_api_latency(args.url, body, args.samples)
        lat_api = _p95(api["times_s"]) * 1000.0
        report["api_latency_ms"] = {"p50": statistics.median(api["times_s"]) * 1000.0,
                                    "p95": lat_api, "samples": len(api["times_s"])}
        api_ok = lat_api <= args.latency_budget_ms
        ok = ok and api_ok
        print(f"http /v1/solve: p95 {lat_api:.0f} ms -> "
              f"{'PASS' if api_ok else 'FAIL'}")

    report["passed"] = ok
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
