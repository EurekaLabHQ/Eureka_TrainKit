# Optional Sandcovery cloud execution

Eureka TrainKit keeps local training as the default. The `trainkit.cloud` package
adds an optional, provider-neutral execution backend; it does not require the
Sandcovery SDK for local workflows.

## Architecture

```text
CLI / FastAPI / dashboard
        |
        v
CloudJobService (shared interface and durable metadata)
        |
        v
CloudRunner  ---> SandcoveryRunner (official SDK, optional)
        |
        v
ephemeral sandbox -> persistent cloud_jobs.db + cloud_artifacts/
```

`CloudTrainingService` translates a validated local configuration into a
`CloudJob`. The uploaded worker calls the existing `TrainKitService`; training,
evaluation, and checkpoint logic are not duplicated in the CLI or HTTP layer.

## Installation and authentication

The official Sandcovery SDK requires Python 3.12 or newer. TrainKit core remains
installable on Python 3.10+, but cloud execution needs a Python 3.12+ environment:

```bash
python3.12 -m venv .venv-cloud
. .venv-cloud/Scripts/activate       # Windows
# . .venv-cloud/bin/activate         # Linux/macOS
pip install -e ".[cloud,classic]"
export SANDCOVERY_API_KEY="..."       # do not commit or print this value
```

The key is read lazily from the environment. It is not included in job metadata,
HTTP responses, or intentional log output. Diagnostics are redacted, but users
should still avoid placing credentials in commands or setup scripts.

## Safety defaults

A new job uses a short-lived CPU sandbox with these defaults:

- size `2x4`, TTL 600 seconds, execution timeout 300 seconds;
- free/sponsored vCPU-hours only, no provider fallbacks, and no network egress;
- one concurrent job by default, a 1 vCPU-hour job budget, and a 100 MiB artifact
  limit;
- service limits of 3600 seconds TTL, one concurrent job, and 10 vCPU-hours.

The runner uses the SDK's `usage.estimate()` response to display the provider,
payer, sandbox size, TTL, estimated vCPU-hour consumption, and estimated and
potential cost before creation. When multiple estimates are returned, all
reviewed provider/payer combinations and the worst-case full-TTL cost are shown.
Every real creation requires `cost_confirmed=True`; an unconfirmed request displays those details and raises
`CloudConfirmationRequired` without creating a sandbox. Resubmit with explicit
confirmation after reviewing them.

Free-hour-only routing is restricted to the documented `sandworm/2x4` route with
`deny_all` egress and a TTL of at most 3600 seconds. The estimate must identify
only `vcpu_hours` payers and `free` capacity, and `billing.balance()` must confirm
sufficient remaining vCPU-hours. If either check cannot be completed, the runner
fails closed before creation, even when `cost_confirmed=True`. The sandbox's
actual provider and payer are checked again after creation and before any command.
The runner also waits for a `creating` sandbox to reach `running` before uploading
files or executing commands.

Paid routing requires `allow_paid`, a positive USD budget, and explicit cost
confirmation. Possible payers come from the estimate; personal provider
credentials additionally require `allow_personal_credentials` and
`personal_credentials_confirmed=True`. There is no silent paid fallback.

Dependency installation or other setup commands require all of the following:
`allow_dependency_install=True`, a non-`deny_all` egress policy with any required
destinations, and `cost_confirmed=True`. Under the current conservative policy,
non-`deny_all` setup also requires explicit paid routing because free vCPU-hour
coverage does not include allowlist egress. The default `python:3.12` image does
not contain TrainKit or the selected ML dependencies. For cloud training, select
an image that already contains them with `--image`, or provide approved setup
commands that install the project and selected extras from an authorized source.

## CLI

```bash
# Inspect persisted jobs without contacting the provider
trainkit --workspace my-project cloud jobs
trainkit --workspace my-project cloud quota

# Submit a bounded generic command after reviewing the preflight confirmation
trainkit --workspace my-project cloud run "python3 -u job.py" --cost-confirm --json

# Train a supported local-data CPU model using an image with TrainKit/ML dependencies
trainkit --workspace my-project cloud train --config config.yaml \
  --image your-registry/trainkit-cpu:3.12 --cost-confirm

# Observe and manage jobs
trainkit --workspace my-project cloud status JOB_ID
trainkit --workspace my-project cloud logs JOB_ID
trainkit --workspace my-project cloud artifacts JOB_ID --output ./downloads
trainkit --workspace my-project cloud cancel JOB_ID
trainkit --workspace my-project cloud cleanup JOB_ID
trainkit --workspace my-project cloud resume JOB_ID --checkpoint ./checkpoint.pt
```

For an explicitly approved network setup, for example:

```bash
trainkit cloud train --config config.yaml \
  --allow-dependency-install \
  --egress allowlist --egress-destination pypi.org \
  --allow-paid --budget-usd 1.0 --cost-confirm
```

Paid routing additionally requires `--allow-paid`, `--cost-confirm`, and a
positive `--budget-usd`. Commands never silently substitute a paid provider
when free capacity is unavailable.

## Python API

```python
from pathlib import Path
from trainkit.cloud import CloudJobService, CloudResourceConfig, CloudTrainingService

jobs = CloudJobService(Path("my-project"))
training = CloudTrainingService(jobs)
job = training.build_job("config.yaml")  # validation/packaging only; no API call
print(jobs.runner.preview_job(job))  # read-only details to review
confirmed = training.build_job(
    "config.yaml", resource_config=CloudResourceConfig(cost_confirmed=True)
)
status = jobs.submit_job(confirmed)
```

`CloudRunner` defines `submit_job`, `get_job_status`, `stream_logs`,
`cancel_job`, `download_artifacts`, and `cleanup_sandbox`. A runner can be
injected for tests or another provider without changing the core engine.

## HTTP and dashboard

The API exposes `/api/cloud/jobs`, `/api/cloud/training`, job status/cancel/
resume/logs/artifacts/cleanup routes, and `/api/cloud/quota`. Cloud log snapshots
are available at `/api/cloud/jobs/{id}/logs`; live updates use
`/ws/cloud/events?job_id=JOB_ID`. The dashboard page is `/cloud` and reads the
same service-backed state. It does not contain demonstration metrics.

API cloud dataset inputs and explicit resume checkpoint paths must remain inside
the configured workspace. A create without `resource.cost_confirmed=true` returns
HTTP 403 with the same preflight details and does not create a sandbox; review the
response and resubmit with confirmation. The API is intended for a trusted local
developer machine and does not provide authentication.

## Persistence and resume

Sandbox storage is ephemeral and is never the system of record. TrainKit persists:

- `cloud_jobs.db`: job definitions, statuses, payer/cost estimates, metrics,
  errors, and artifact references;
- `cloud_artifacts/<job_id>/`: execution logs, failure/result JSON, artifact
  manifest, checkpoints, model files, and worker result metadata;
- the worker's `cloud_result.json` and a copy of `trainkit.db` in the downloaded
  artifact directory for checkpoint-based resume.

Resume creates a new cloud job and re-uploads persisted state plus the selected
checkpoint. It does not overwrite the original job or its artifacts.
Automatic selection prefers `final.pt` or `final.pkl`, then the highest numbered
epoch checkpoint. It skips `best.pt` and training logs. For custom checkpoint
formats outside `.pt`, `.pth`, `.pkl`, `.joblib`, `.bin` and `.safetensors`,
provide the checkpoint path explicitly.

## Supported workloads and limitations

Currently supported cloud training inputs are local CSV, JSON, JSONL/NDJSON, and
TXT files, or explicit in-memory records. Supported models are scikit-learn
logistic regression and random forest, and small PyTorch MLP classification
workflows on CPU.

Not supported yet: CNN or ImageFolder cloud training, GPU/accelerator jobs, LLM
or LoRA fine-tuning, Hugging Face downloads, mixed-precision cloud training, and
arbitrary remote model downloads. Local execution and all existing local
commands remain available when Sandcovery is unavailable.

All normal cloud tests are mocked. No real Sandcovery account, paid credit, GPU,
or provider compatibility is claimed by the test suite. The separate live smoke
test in `tests/integration/test_cloud_live.py` is skipped unless
`TRAINKIT_CLOUD_LIVE_TESTS=1` is explicitly set. It prints the preflight details
and then requires interactive confirmation or the separate
`TRAINKIT_CLOUD_LIVE_CONFIRM=1` authorization. Only after explicit developer
authorization and cost/security review, the opt-in command is:

```bash
TRAINKIT_CLOUD_LIVE_TESTS=1 TRAINKIT_CLOUD_LIVE_CONFIRM=1 \
  python -m pytest tests/integration/test_cloud_live.py
```

No live cloud execution is part of the normal development or mocked test run.
