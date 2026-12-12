# PNP permeation API — documentation

This package computes the steady-state permeation of ions through a thin
membrane by solving the coupled Poisson–Nernst–Planck (PNP) system in one
dimension, and records every result as an auditable flux report.

| Document | Contents |
| --- | --- |
| [theory.md](theory.md) | Physical model, non-dimensionalisation, discretisation, solver |
| [api.md](api.md) | HTTP endpoints and the Python API, with request/response examples |
| [report-schema.md](report-schema.md) | Flux-report JSON schema, hashing, and the audit ledger |
| [operations.md](operations.md) | Deployment, the 99.9 % read path, and the resource benchmarks |

## Quick start

```bash
# solve one problem from a JSON file and append the report to the ledger
PYTHONPATH=/workspace python -m pnp_api solve problem.json --ledger flux_reports.jsonl

# run the compute service (solving) and the read service (report retrieval)
PYTHONPATH=/workspace python -m pnp_api serve --ledger flux_reports.jsonl --port 8000
PYTHONPATH=/workspace python -m pnp_api read  --ledger flux_reports.jsonl --port 8001

# check that the ledger has not been edited
PYTHONPATH=/workspace python -m pnp_api verify --ledger flux_reports.jsonl
```

## What the supplier gets

For a fixed membrane (species, diffusivities, partition coefficients,
thickness) the API answers, for any pair of bath concentrations and applied
voltage:

* the steady flux of each ion (mol m⁻² s⁻¹), with the face-to-face spread that
  quantifies the discretisation error,
* the transference number of each ion and the area-specific resistance,
* the total charge-current density,
* objective acceptance checks (flux conservation, interior electroneutrality,
  Debye resolution, non-negative concentrations) with the numbers behind them,
* two SHA-256 hashes: one for the document (committed to the ledger) and one
  for the computation (stable across repeat runs).

The four acceptance regimes named in the brief — zero-valence ions, abrupt
partition-coefficient jumps, identical baths, and electroneutrality at very low
concentration — each have dedicated tests in `tests/test_acceptance.py` and
dedicated sections in [theory.md](theory.md#4-acceptance-regimes).
