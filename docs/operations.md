# Operations

## Topology

```
            ┌─────────────────────────┐        ┌──────────────────────────┐
 clients ──►│ compute service :8000   │──write─►│ flux_reports.jsonl       │
 (solve,    │  - solver + report      │        │ (append-only, hash chain)│
  compare)  │  - bounded solve pool   │        └────────────┬─────────────┘
            └─────────────────────────┘                     │ read + retry,
                                                             │ LRU hot set
            ┌─────────────────────────┐                      │
 clients ──►│ read service  :8001     │◄─────────────────────┘
 (fetch)    │  - no solver imported   │
            └─────────────────────────┘
```

The split is the 99.9 % availability design. The read service never imports
`pnp_api.solver`; a memory spike, slow solve or hard crash on the compute side
cannot take it down. Reports are served from a bounded LRU first and the
ledger second, and every ledger access is wrapped in a small bounded retry. If
the ledger is momentarily unreadable, cached reports are still served and only
uncached fetches fail — `/readyz` reports the dependency as unhealthy.

## Resource budgets

| Target | Measured | Command |
| --- | --- | --- |
| Transient memory ≤ 480 MiB at 100 000 nodes | **133 MiB** incremental (182 MiB peak RSS) | `python scripts/bench.py` |
| Page compute p95 ≤ 300 ms | **32 ms** in-process (4 001 nodes), **38 ms** over HTTP | same, plus `--url` |
| Read availability ≥ 99.9 % | **1.000** at 25 req/s, including after `kill -9` of the compute service | `python scripts/availability.py` |

The memory probe runs in a separate `-I` child so interpreter and import cost
is not charged to the solver; it reports both incremental (peak − baseline)
and absolute peak RSS. The bench uses a two-species problem with a 10×
partition contrast and 0.2 V bias, i.e. the debye-graded mesh is actually
graded. Exit status is non-zero if any budget is missed, so it can gate CI.

### Why the numbers hold

* **Memory.** The unknowns are `(S+1)×N` float64; per Newton iteration the
  only heavy allocation is the banded Jacobian `(4S+3)×(S+1)N` and one banded
  LU. At 100k nodes with S=2 that is ~20 MB and ~16 MB respectively. All
  iteration buffers are allocated once in `_System.__init__` and reused with
  `overwrite_ab`/`overwrite_b`. Nothing scales with the number of iterations.
* **Latency.** One banded LU per Newton iteration, ~3–9 iterations after
  continuation, no dense matrices. Voltage continuation starts from the
  previous stage, so a sweep reuses the profile.
* **Availability.** Two processes, no solver dependency on the read path,
  LRU + retry + `verify()`-based readiness.

## Running

```bash
export PNP_LEDGER=/var/lib/pnp/reports.jsonl

# compute (one writer per ledger file)
python -m pnp_api serve --ledger "$PNP_LEDGER" --host 0.0.0.0 --port 8000 \
                        --concurrency 4 --queue-timeout 2.0

# read replicas (stateless, can run on the same host or another)
python -m pnp_api read --ledger "$PNP_LEDGER" --host 0.0.0.0 --port 8001
```

Both are plain ASGI apps (`service.compute_app`, `service.read_app`) and can be
served by `uvicorn`/`gunicorn` with a uvicorn worker directly. For multiple
compute workers, either give each its own ledger and merge offline, or put a
single writer in front — the ledger's hash chain assumes one writer at a time.

### Health and readiness

| Endpoint | Process | Meaning |
| --- | --- | --- |
| `/healthz` | both | Process alive |
| `/readyz` | compute | Ready and accepting work |
| `/readyz` | read | 503 unless shutting down **and** ledger chain verifies |
| `/metrics` | both | Prometheus counters |

Point the load balancer at `/readyz`; alert on `pnp_read_failures_total` and on
`/v1/ledger/verify` returning `ok:false`.

### Backpressure

The compute service allows `PNP_MAX_CONCURRENCY` simultaneous solves (default
4) and waits at most `PNP_QUEUE_TIMEOUT` (2 s) for a slot. Beyond that it
returns `503 busy` with a retry hint instead of growing an unbounded queue.
This is what keeps the 480 MiB ceiling valid under load — queueing more than a
handful of 100k-node solves would exceed it regardless of per-solve efficiency.
Tune `--concurrency` so `concurrency × per-solve peak RSS ≤ the container
limit`.

## Storage and audit

* The ledger is append-only JSONL, one record per line, written with a single
  `O_APPEND` `write()` + `fsync`. A crash can tear only the final line;
  earlier history is never rewritten.
* Each record commits to the previous one (`prev_sha256`), so deletions,
  reorderings and edits are detectable. `python -m pnp_api verify --ledger …`
  exits 0 only when the chain is intact.
* Back up by copying the file (or using a filesystem snapshot); a partial copy
  simply fails verification of the tail.
* Rotation: stop the compute service, move the file, restart. The new file
  starts a fresh chain at `seq 0`; keep the old file with its own verification
  result. Do not truncate or edit an existing ledger.

## Failure behaviour

| Failure | Behaviour |
| --- | --- |
| Solver not converging | `422 not_converged`; no report is persisted; the partial state is a `SolverError` with residual/step |
| Invalid payload | `422 invalid_problem` with the validation message |
| Ledger write fails during a solve | Result is returned and cached; persistence is skipped silently (a storage failure must not discard a valid computation). `/v1/ledger/verify` and the read service will show the gap |
| Ledger read fails on the read path | Cached copy served; `/readyz` 503 until reading works again |
| Compute process dies | Read service unaffected; `/v1/solve` unavailable until restarted |
| Disk full | Computes still return; appends fail; audit records that weren't written are lost and must be re-run |

## Verification checklist

```bash
# unit + acceptance tests
PYTHONPATH=/workspace python -m pytest tests -q

# resource budgets (exit non-zero on miss)
PYTHONPATH=/workspace python scripts/bench.py --json-out bench.json

# availability (start serve+read first)
PYTHONPATH=/workspace python scripts/availability.py \
    --url http://127.0.0.1:8001 --seconds 60 --rate 20 --target 0.999

# audit chain
PYTHONPATH=/workspace python -m pnp_api verify --ledger "$PNP_LEDGER"
```

The test suite covers the four acceptance regimes (neutral ions, partition
jumps, identical baths, low-concentration electroneutrality), the analytic
Jacobian against finite differences, the report schema and hashes, ledger
tamper detection, both services, and the CLI.
