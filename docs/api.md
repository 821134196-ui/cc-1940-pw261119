# API reference

Two FastAPI applications are exposed by `pnp_api.service`:

* `compute_app` — solves problems, compares cases, writes reports. Solves run
  in a bounded thread pool.
* `read_app` — read-only report retrieval. It never imports the solver, so a
  crash or memory spike on the compute side cannot take the read path down.

Start them with the CLI:

```bash
python -m pnp_api serve --ledger reports.jsonl --port 8000   # compute_app
python -m pnp_api read  --ledger reports.jsonl --port 8001   # read_app
```

Both print OpenAPI docs at `/docs`.

## Problem payload

The same JSON object is accepted by `POST /v1/solve` and as the `base` of
`POST /v1/compare`.

```json
{
  "label": "NaCl 10 mM / 0.2 V",
  "species": [
    {"name": "Na", "charge": 1, "diffusivity_m2_s": 1.0e-9,
     "partition_segments": [{"x0": 0.0, "x1": 0.6, "coefficient": 1.0},
                            {"x0": 0.6, "x1": 1.0, "coefficient": 0.2}]},
    {"name": "Cl", "charge": -1, "diffusivity_m2_s": 1.0e-9,
     "partition_segments": [{"x0": 0.0, "x1": 0.6, "coefficient": 1.0},
                            {"x0": 0.6, "x1": 1.0, "coefficient": 0.2}]}
  ],
  "left":  {"concentrations": {"Na": 10.0, "Cl": 10.0}, "potential_v": 0.0},
  "right": {"concentrations": {"Na": 10.0, "Cl": 10.0}, "potential_v": 0.2},
  "geometry": {"thickness_m": 1.0e-4, "relative_permittivity": 78.4},
  "mesh": {"nodes": 4001, "points_per_debye": 0.5},
  "actor": "process-engineer-1",
  "notes": "screening run",
  "persist": true
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `label` | `""` | Free-text tag echoed into the report and CSV export |
| `species[].name` | required | Unique, 1–64 chars |
| `species[].charge` | `0.0` | Charge number, `\|z\| ≤ 8`; `0` is a neutral solute |
| `species[].diffusivity_m2_s` | required | `> 0` |
| `species[].partition_segments` | required | Contiguous `{x0, x1, coefficient}` tiling `[0, 1]`, `coefficient > 0`; at most 8 species |
| `left/right.concentrations` | required | List in species order, or object keyed by name (mol m⁻³). Non-negative |
| `left/right.potential_v` | `0.0` | Electrode potential (V) |
| `geometry.thickness_m` | `1e-4` | Film thickness |
| `geometry.relative_permittivity` | `78.4` | Solvent permittivity |
| `temperature_k` | `298.15` | 100–1000 K |
| `mesh.nodes` | `4001` | 8–1,000,000 |
| `mesh.points_per_debye` | `0.5` | 0.1–20 |
| `actor`, `notes` | `""` | Recorded in the report (attestation metadata) |
| `persist` | `true` | Append to the audit ledger |

All species must use the same breakpoints, so one mesh can place nodes on every
interface. Legacy payloads with a single-element `coefficients` list are still
accepted.

## Compute endpoints

### `POST /v1/solve` → flux report

Returns the full report documented in [report-schema.md](report-schema.md).
The response header `X-Compute-Ms` carries the wall time.

Errors are always `{"error": {"code": "...", "detail": "..."}}`:

| Status | `code` | Cause |
| --- | --- | --- |
| 400 | `bad_json`, `bad_body` | Body is not a JSON object |
| 422 | `invalid_problem` | Failed validation (bad segment tiling, negative D, ...) |
| 422 | `not_converged` | Newton could not reach a consistent state |
| 500 | `report_error` | Report contained a non-finite number |
| 503 | `busy` | All compute slots busy beyond `queue_timeout_s`; retry |

The semaphore is bounded (`PNP_MAX_CONCURRENCY`, default 4). Excess work is
rejected promptly rather than queued without limit; this is what keeps the
memory ceiling meaningful under load.

### `POST /v1/compare` → comparison table

Solves one membrane at several bath/voltage conditions. Species, geometry and
mesh come from `base`; each case overrides `left`/`right` and may carry a
`label`. At most 64 cases.

```json
{
  "base": { "species": [...], "left": {...}, "right": {...}, "mesh": {...} },
  "cases": [
    {"left": {"concentrations": {"Na": 10, "Cl": 10}},
     "right": {"concentrations": {"Na": 10, "Cl": 10}, "potential_v": 0.0},
     "label": "0 V"},
    {"left": {"concentrations": {"Na": 10, "Cl": 10}},
     "right": {"concentrations": {"Na": 10, "Cl": 10}, "potential_v": 0.2},
     "label": "0.2 V"}
  ]
}
```

```json
{
  "base_input_hash": "…",
  "species_order": ["Na", "Cl"],
  "rows": [
    {"label": "0 V", "input_hash": "…", "document_sha256": "…",
     "left_potential_v": 0, "right_potential_v": 0, "applied_voltage_v": 0,
     "left_concentrations": [10, 10], "right_concentrations": [10, 10],
     "species": [{"name": "Na", "flux_mol_m2_s": 0, "flux_abs_mol_m2_s": 0,
                  "transference_number": 0}, …],
     "acceptance_passed": true}
  ]
}
```

### `GET /v1/compare.csv?hashes=a,b,c`

Renders stored reports as CSV for a spreadsheet:
`label, voltage_v, <species>_flux_mol_m2_s, <species>_transference, …`.

### `GET /v1/reports/{document_sha256}`

Fetch a stored report by its document hash. 404 when unknown.

### `GET /v1/reports/by-input/{input_hash}`

The most recent report for the canonical problem (ignores actor/notes).

### `GET /v1/reports/by-compute/{compute_sha256}`

Fetch by the deterministic result hash. This is the hash to use when asking
"has this exact computation been done before?" — it is stable across runs even
though the document hash includes the timestamp.

### `GET /v1/ledger/verify`

Walks the hash chain; returns `{"ok": true, "records": N, "head": "…"}` or
`{"ok": false, "records": k, "error": "…"}` identifying the first broken
record.

### `GET /metrics`

Prometheus text format: solves, failures, cache hits/misses, cache size,
uptime.

## Read endpoints

Identical paths for retrieval without any solve code loaded:

* `GET /v1/reports/{document_sha256}` — with `ETag`
* `GET /v1/reports?limit=50&offset=0` — paginated listing
* `GET /v1/ledger/verify`
* `GET /metrics`
* `GET /healthz`, `GET /readyz`

`/readyz` returns 503 when the read process is shutting down **or** the ledger
is unverifiable; a report fetch falls back to the in-memory LRU if the ledger
read fails, so a storage blip degrades freshness, not availability.

## Python API

```python
from pnp_api import Problem, Segment, Side, Species, solve
from pnp_api.report import build_report, FluxLedger

species = (
    Species("Na", 1.0, 1e-9, (Segment(0.0, 0.6, 1.0), Segment(0.6, 1.0, 0.2))),
    Species("Cl", -1.0, 1e-9, (Segment(0.0, 0.6, 1.0), Segment(0.6, 1.0, 0.2))),
)
problem = Problem(species, Side((10.0, 10.0)), Side((10.0, 10.0), 0.2),
                  nodes=4001, points_per_debye=0.5, label="run 1")
result = solve(problem)

result.flux                  # (S,) mol m^-2 s^-1, +x direction
result.concentration         # (S, N) mol m^-3
result.psi                   # (N,) dimensionless, phi / VT
result.flux_conservation_error
result.stats.lambda_over_L

report = build_report(problem, result, actor="me")
FluxLedger("reports.jsonl").append(report)
```

`from_payload(dict)` builds and validates a `Problem` from the JSON payload;
`validate(problem)` raises `SpecError` on an ill-posed problem.

A `warm_start=` result from a compatible problem (same thickness, species
charges) seeds the next solve, which is how the compare loop stays under the
latency budget when sweeping voltages.

## Configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `PNP_LEDGER` | `./flux_reports.jsonl` | Ledger path (module import time) |
| `PNP_CACHE_SIZE` | `512` | LRU capacity for reports |
| `PNP_MAX_CONCURRENCY` | `4` | Simultaneous solves |
| `PNP_QUEUE_TIMEOUT` | `2.0` | Seconds to wait for a solve slot |
