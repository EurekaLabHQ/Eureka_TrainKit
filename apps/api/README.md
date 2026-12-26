# Eureka TrainKit API (apps/api)

**Status: planned — not yet implemented.**

This app will host the FastAPI backend for the TrainKit web dashboard. It will
expose the core engine (`packages/trainkit`) over HTTP; it contains no
training logic of its own.

## Planned endpoints

| Method | Path | Purpose |
| ------ | ---- | ------- |
| GET | `/health` | Service and storage health |
| GET | `/experiments` | List experiments (optional `status` filter) |
| POST | `/experiments` | Create an experiment from an `ExperimentConfig` |
| GET | `/experiments/{id}` | Experiment details |
| DELETE | `/experiments/{id}` | Delete an experiment |
| POST | `/experiments/{id}/runs` | Start a training run |
| GET | `/experiments/{id}/runs` | List runs with metrics |
| GET | `/experiments/{id}/artifacts` | List artifacts |

## Stack (planned)

FastAPI + Pydantic (request/response models reuse `trainkit.core.config`).

Implement in Phase 3 of `IMPLEMENTATION_PLAN.md`.
