# Flux report schema and audit ledger

`SCHEMA_VERSION = "pnp-flux-report/1"`.

A report is a single JSON object. It is **canonically serialised** for hashing
(sorted keys, no insignificant whitespace, ASCII escapes, no NaN/Infinity), so
the same report always yields the same bytes. The solver refuses to emit a
report containing a non-finite number (`ReportError`).

## Top-level structure

| Key | Type | Contents |
| --- | --- | --- |
| `schema_version` | string | `pnp-flux-report/1` |
| `created_at` | string | UTC ISO-8601, seconds precision |
| `actor` | string | Who requested the run (attestation, not hashed into the result hash) |
| `notes` | string | Free text |
| `input_hash` | hex | SHA-256 of the canonical problem (see below) |
| `problem` | object | Full canonical problem — enough to re-run |
| `method` | object | Discretisation, tolerances, linear/nonlinear solver, mesh |
| `species` | array | One entry per species with its flux figures |
| `metrics` | object | Global transport and acceptance metrics |
| `acceptance` | object | Pass/fail checks with values and criteria |
| `stats` | object | Newton iterations, convergence flag, messages |
| `document_sha256` | hex | Hash of everything above |
| `compute_sha256` | hex | Deterministic result hash (stable across runs) |

## `problem`

`Problem.canonical()` — sorted, round-trippable:

```json
{
  "species": [
    {"name": "Na", "charge": 1, "diffusivity": 1e-09,
     "segments": [{"x0": 0, "x1": 1, "coefficient": 1}]}
  ],
  "left":  {"concentrations": [10, 10], "potential": 0},
  "right": {"concentrations": [10, 10], "potential": 0.2},
  "thickness": 0.0001,
  "relative_permittivity": 78.4,
  "temperature": 298.15,
  "nodes": 1001,
  "points_per_debye": 1,
  "label": ""
}
```

`input_hash = sha256(canonical_json(problem))`. Two requests with the same
physics produce the same `input_hash` regardless of `actor`, `notes`,
`persist`, or key order in the request.

## `species[]`

```json
{
  "name": "Na",
  "charge": 1,
  "diffusivity_m2_s": 1e-09,
  "flux_mol_m2_s": -0.00024617131792249107,
  "flux_direction": "-x",
  "flux_abs_mol_m2_s": 0.00024617131792249107,
  "flux_face_std_mol_m2_s": 1.1478018817790121e-16,
  "flux_relative_spread": 4.66261419675385e-13,
  "transference_number": 0.5000276101995473,
  "area_specific_resistance_ohm_m2": 812.442333606759
}
```

* `flux_mol_m2_s` is the mean over all faces, signed in the +x direction
  (left bath → right bath). A positive applied voltage drives cations towards
  −x and anions towards +x.
* `flux_face_std_mol_m2_s` / `flux_relative_spread` quantify the discretisation
  error: in an exact steady state every face carries the same flux, so the
  spread is a direct, mesh-aware error bar.
* `transference_number = z_i J_i / Σ_j z_j J_j`; the numbers sum to 1 when
  `I ≠ 0`, and all are 0 when `I = 0`.
* `area_specific_resistance_ohm_m2 = |V| / |J_i|`; `null` when the flux is
  zero.

## `metrics`

```json
{
  "interior_charge_neutrality_error": 2.75e-14,
  "max_charge_neutrality_error": 0.818,
  "flux_conservation_error": 4.66e-13,
  "charge_current_density_a_m2": -47.5,
  "wall_charge_density_mol_m3": [9, 9],
  "debye_length_over_thickness": 4.30e-05,
  "wall_spacing": 4.30e-05,
  "debye_resolved": true,
  "resolved_scales": {"voltage_stages": 2, "partition_stages": 1},
  "newton_iterations": 9,
  "scaled_residual_inf": 1.68e-15,
  "elapsed_s": 0.0186
}
```

`interior_charge_neutrality_error` is measured over the central half of the
film, `max_charge_neutrality_error` over every node (including the Debye
layers, where net charge is physical). `wall_charge_density_mol_m3` is the net
charge at the two wall nodes; for asymmetric partition coefficients it is
non-zero and equals the bath-side imbalance left outside the modelled film.

## `acceptance`

Every criterion is restated in the report so a reviewer can re-evaluate it
from the numbers alone.

| Check | Passes when |
| --- | --- |
| `converged` | Newton reached the scaled residual target |
| `flux_conservation` | `flux_conservation_error <= 1e-6` |
| `interior_neutrality` | `interior_charge_neutrality_error <= 1e-4` |
| `debye_resolution` | wall spacing ≤ λ_D / points_per_debye, or λ_D ≥ L |
| `non_negative_concentration` | `min c >= -1e-12 · max(1, max c)` |
| `all_passed` | every check above passes |

A failed check is not hidden: it is recorded with its value, and consumers
(`/v1/compare`, CSV) surface `acceptance_passed` per row.

## Hashing

Two hashes serve different audit questions.

**`document_sha256`** — commits to the whole document *except* the two hash
fields themselves:

```python
body = {k: v for k, v in report.items()
        if k not in ("document_sha256", "compute_sha256")}
document_sha256 = sha256(canonical_json(body))
```

It therefore fixes the timestamp, actor and notes. This is the value stored in
the ledger, used in URLs and ETags, and checked on every append and verify.

**`compute_sha256`** — the *result identity*. It covers
`schema_version`, `input_hash`, `problem`, `method`, `species`, `metrics`
(minus `elapsed_s` and `newton_iterations`) and `acceptance`:

```python
metrics = {k: v for k, v in report["metrics"].items()
           if k not in ("elapsed_s", "newton_iterations")}
compute_sha256 = sha256(canonical_json({...}))
```

Two runs of the same request share `compute_sha256` even though
`document_sha256` differs (the timestamp changes). Use it to answer "was this
computation already audited?"; use `document_sha256` to point at one attested
record.

## Ledger

`FluxLedger(path)` stores one canonical JSON object per line:

```json
{"seq": 0,
 "prev_sha256": "000…0",
 "report": { … },
 "record_sha256": "8e32…"}
```

where

```
record_sha256 = sha256(canonical_json({"seq": seq, "prev_sha256": prev, "report": report}))
```

Properties:

* **Append-only.** Each append is a single `O_APPEND` `write()` of one
  complete line followed by `fsync`. Existing bytes are never rewritten, so a
  crash can at worst leave a torn final line (reported by `verify`); earlier
  records are untouched. Appends are O(1) — the tail is found by reading 4 KiB
  blocks backwards, not by scanning the file.
* **Tamper-evident.** Editing any earlier record breaks either its own
  `record_sha256`, the `prev_sha256` of its successor, or the document hash
  check. `verify()` returns the index and reason of the first break, and both
  services expose it at `/v1/ledger/verify`.
* **Cross-process safe for a single writer.** The compute service holds a
  thread lock and writes with `O_APPEND`; the audit trail assumes one writer
  process (run a single compute replica per ledger file).

`FluxLedger.get(document_sha256)` scans the file linearly; the read service
fronts it with an LRU keyed by both document and input hash, so page-level
reads do not touch the ledger after the first fetch.

## Worked audit example

```bash
# 1. compute and persist
python -m pnp_api solve problem.json --ledger reports.jsonl > report.json

# 2. later, independent of the compute process
python -m pnp_api verify --ledger reports.jsonl
# {"ok": true, "records": 1, "head": "8e32…"}

# 3. re-derive the document hash from the stored report
python - <<'PY'
import json
from pnp_api.report import document_hash
r = json.load(open("report.json"))
assert document_hash(r) == r["document_sha256"]
print("verified", r["compute_sha256"])
PY
```

Because `input_hash` covers the full problem, a reviewer can also re-solve
`report["problem"]` and compare `compute_sha256` without trusting the original
machine.
