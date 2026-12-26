# Eureka TrainKit API

FastAPI transport for the local TrainKit dashboard and optional cloud jobs. The
API contains no model or training implementation: it delegates workflows to
`TrainKitService`, `CloudJobService`, `ExperimentManager`, `DataHub`, and the
hardware adapters in `packages/trainkit`. Cloud routes are lazy and do not require
the Sandcovery SDK until a provider request is made.

## Run

```bash
pip install -e ".[api,classic,dev]"
export TRAINKIT_WORKSPACE=/path/to/workspace
trainkit-api
# or: python -m trainkit_api
```

The default bind address is `127.0.0.1:8000`. Override it with
`TRAINKIT_API_HOST` and `TRAINKIT_API_PORT`. The workspace defaults to
`./workspace`; `ETK_WORKSPACE` is also accepted for compatibility. Interactive
OpenAPI documentation is available at `/docs`.

## REST endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | API, SQLite, and artifact health |
| GET | `/api/project` | Current workspace, counts, health, and recent experiments |
| POST | `/api/project/init` | Initialize workspace data/artifact directories |
| GET | `/api/hardware` | Actual runtime device capabilities |
| GET | `/api/datasets` | List immutable DataHub datasets |
| POST | `/api/datasets/import` | Upload a dataset file as multipart form data |
| POST | `/api/datasets/import/path` | Import a server-local file or directory |
| GET | `/api/datasets/{id}` | Dataset metadata, fields, and preview |
| GET | `/api/datasets/{id}/validate` | Read-only validation report |
| POST | `/api/datasets/build` | Build and persist a dataset split version |
| GET | `/api/models` | Supported model adapters and dependency extras |
| GET | `/api/models/registry` | Checkpoints persisted by experiments |
| POST | `/api/models/export` | Copy a checkpoint into workspace exports |
| POST | `/api/training/runs` | Validate configuration and launch a background job |
| GET | `/api/training/runs` | Jobs in the current API process |
| GET | `/api/training/runs/{job_id}` | Real job status, IDs, metrics, and errors |
| GET | `/api/experiments` | List experiments, optionally filtered by `status` |
| POST | `/api/experiments` | Create a metadata-only experiment from a config mapping |
| GET | `/api/experiments/{id}` | Config, metrics, runs, logs, and associations |
| DELETE | `/api/experiments/{id}` | Delete experiment metadata |
| GET | `/api/experiments/{id}/runs` | Persisted run history |
| GET | `/api/experiments/{id}/artifacts` | Artifact files and associations |
| POST | `/api/experiments/{id}/reports` | Generate a reproducibility report |
| POST | `/api/evaluation/runs` | Evaluate a persisted experiment checkpoint |
| GET | `/api/evaluation/{id}` | Persisted evaluation metrics and history |
| GET / POST | `/api/cloud/jobs` | List or submit provider-neutral cloud jobs |
| POST | `/api/cloud/training` | Submit a validated cloud training job |
| GET | `/api/cloud/jobs/{id}` | Latest cloud job status and metrics |
| POST | `/api/cloud/jobs/{id}/cancel` | Cancel and destroy a cloud sandbox |
| POST | `/api/cloud/jobs/{id}/resume` | Resume from persisted checkpoint state |
| GET | `/api/cloud/jobs/{id}/logs` | Non-blocking redacted log snapshot |
| GET / POST | `/api/cloud/jobs/{id}/artifacts` | List or download persistent artifacts |
| POST | `/api/cloud/jobs/{id}/cleanup` | Destroy a sandbox while retaining metadata |
| GET | `/api/cloud/quota` | Local concurrency and vCPU-hour reservations |

Errors use an `error` object with `code`, `message`, `stage`, and `details`.
Validation failures use HTTP 422; missing resources use 404; missing optional
ML dependencies use 503. Cloud creates require explicit confirmation: an
unconfirmed request returns HTTP 403 with provider, payer, resource, quota, and
cost details and does not create a sandbox. Review those details and resubmit
with `resource.cost_confirmed=true` (or the `config` alias).

### Launch a real training job

```bash
curl -X POST http://127.0.0.1:8000/api/training/runs \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "dashboard-run",
    "dataset_id": "DATASET_UUID",
    "target_column": "target",
    "model": {"name": "logistic_regression", "framework": "sklearn"},
    "training": {"epochs": 1, "test_size": 0.2, "random_state": 42},
    "evaluation": {"metrics": ["accuracy", "f1"]},
    "hardware": {"device": "auto"}
  }'
```

The response is HTTP 202 with a `job_id`. A full canonical `CoreConfig` mapping
can be supplied as `config` instead of the flat dataset/model fields. Dataset
IDs select the immutable raw copy in DataHub; relative server-local import paths
are resolved inside the workspace.

## WebSocket events

Connect to:

```text
ws://127.0.0.1:8000/ws/events?job_id=JOB_UUID
```

The first message is a `job_snapshot`. Subsequent `job_event` messages contain
`job_started`, `run_started`, core `TrainingEvent` values such as `epoch_end`,
and terminal `job_completed` or `job_failed` events. Event history is replayed
for late subscribers, so a monitor can connect after a job has started. The
browser client also polls job status as a fallback.

Cloud jobs use `/ws/cloud/events?job_id=JOB_ID`. It sends a `job_snapshot`,
redacted `log_event` messages, and `job_status` updates until a terminal state.
The dashboard Cloud Jobs page uses the HTTP snapshots as a fallback.

Jobs use local daemon threads and an in-memory broker. They are intentionally
not durable workers: an API restart ends active job handles, while SQLite
experiment/run records and artifacts remain available. No Redis, Celery,
Kubernetes, or other distributed infrastructure is required.

## Dashboard development

The Vite server proxies `/api` and `/ws` to this API. See
[apps/web/README.md](../web/README.md) for the eight connected pages and
frontend commands. CORS origins can be extended with the comma-separated
`TRAINKIT_CORS_ORIGINS` environment variable. The API is intended for a trusted
local developer machine and does not provide authentication.
