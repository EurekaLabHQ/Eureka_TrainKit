# Eureka TrainKit Web Dashboard

React + TypeScript + Tailwind CSS dashboard connected to the FastAPI application
in `apps/api`. Recharts visualizes metrics from real training and evaluation
events; production screens do not contain demonstration results.

## Run locally

Start the API first as described in [apps/api/README.md](../api/README.md), then:

```bash
cd apps/web
npm ci
npm run dev
```

Vite listens on the usual local development address and proxies `/api` and `/ws`
to `127.0.0.1:8000`. The dashboard routes are:

| Route          | Page                   | Backend integration                                                       |
| -------------- | ---------------------- | ------------------------------------------------------------------------- |
| `/`            | Overview Dashboard     | Project counts, recent experiments, datasets, storage, and hardware       |
| `/datasets`    | Dataset Manager        | Upload/path import, inspection, validation, and split versions            |
| `/pipeline`    | Pipeline Configuration | Dataset/model/hardware selection and real job launch                      |
| `/models`      | Model Studio           | Supported adapters, runtime probes, and registry count                    |
| `/training`    | Live Training Monitor  | Job snapshots, WebSocket events, polling fallback, and epoch charts       |
| `/evaluation`  | Evaluation Center      | On-demand EvalLab runs, persisted metrics, matrices, and per-class charts |
| `/experiments` | Experiment History     | Details, runs, logs, reports, and metadata deletion                       |
| `/registry`    | Model Registry         | Persisted checkpoints and workspace exports                               |
| `/cloud`       | Cloud Jobs             | Real cloud status, quota, logs, metrics, artifacts, cancel, and resume     |

Every data view has loading, error, retry, and empty states. A missing backend
or an empty workspace is shown explicitly rather than replaced with sample
metrics.

## Configuration

The default client uses same-origin `/api` and `/ws` paths through the Vite
proxy. For a separately hosted API, set:

```bash
VITE_API_BASE_URL=http://127.0.0.1:8000/api
VITE_WS_URL=ws://127.0.0.1:8000/ws
```

`VITE_WS_URL` is the base WebSocket path; the client appends `/events?job_id=...`.
The API's `TRAINKIT_CORS_ORIGINS` setting must allow the dashboard origin when
it is not same-origin.

## Checks

```bash
npm run typecheck
npm run lint
npm test
npm run build
```

The unit tests cover API response/error handling and value formatting. The
Python integration suite in `tests/integration/test_api_dashboard.py` covers
real imports, background training, WebSocket delivery, evaluation, reports,
and registry export.

## Limitations

- Training jobs are local API-process jobs, not durable distributed workers.
  Persisted experiments survive API restarts; active job handles do not.
- The shared service currently evaluates classification metrics through the
  dashboard. Regression remains available through the Python training API.
- Hardware availability is reported only after runtime checks. Physical GPU
  compatibility still requires target-machine validation.
- The API is intended for a trusted local developer environment and has no
  authentication or multi-user isolation.
- Cloud Jobs reads real `CloudJobService` state. Sandcovery provider behavior is
  mocked in tests; no live cloud or paid routing compatibility is claimed.
