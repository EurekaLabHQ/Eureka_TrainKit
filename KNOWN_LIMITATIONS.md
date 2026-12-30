# Eureka TrainKit v0.1.0 Known Limitations

Original audit: 2026-12-26 (UTC). Status updated: 2026-12-30 (UTC).

[Main CI run 52071617593](https://github.com/EurekaLabHQ/Eureka_TrainKit/actions/runs/52071617593)
passed. The [test report](TEST_REPORT.md) separates current results from the
original audit. The [release checklist](RELEASE_CHECKLIST.md) remains blocked.

This document records limitations that must not be hidden by a release claim. It
includes confirmed defects, unsupported combinations, and features that remain
unfinished. See [TEST_REPORT.md](TEST_REPORT.md) for commands and reproductions and
[RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for the release decision.

## Confirmed defects and unsupported combinations

| Area | Limitation | Impact / required action |
| --- | --- | --- |
| BCE loss | Default two-class MLP output is incompatible with `binary_cross_entropy`. | Training fails unless a special one-output configuration is supplied; validate and test the supported configuration. |
| CNN service input | The record encoder emits flat vectors, while the CNN trainer expects shaped image tensors or a square flat width. | CNN through CLI/API record workflows can fail even though it is listed by `model list`. Provide an image pipeline or reject it explicitly. |
| Device propagation | `TrainingConfig.device` is not copied by `TrainingEngineConfig.from_value`. | Python API users can silently train on CPU after requesting another device. |
| Legacy PyTorch resume | Version 1 lacks loader and early-stopping state and may pair best weights with later optimizer state. | Evaluation remains available. Resume warns and reports `legacy_approximate`. |
| Legacy checkpoint history | Migration preserves surviving associations. | Rows overwritten before migration cannot be reconstructed. |
| Legacy dataset reproducibility | Local classifier restore requires a uniquely associated dataset, saved copy or inline records, encoder and matching split checksum. | Ambiguous or unverifiable history requires a new experiment. Preserve the workspace database and artifacts together. |
| LLM output directories | Adapter and checkpoint directories are shared across runs with the same configuration. | A second real run can fail with `llm_adapter_output_exists`; checkpoint rotation can affect another run. Namespace outputs per run. |
| Version metadata | Reports query distribution `trainkit`, while the package is `eureka-trainkit`. | Reproducibility reports can contain `unknown` instead of the actual version. |
| ImageFolder tests | The test PNG has a bad IDAT checksum; Pillow verification rejects it. The fallback can behave differently without Pillow. | The unit suite is environment-dependent and Pillow is not declared in the base/test dependencies. Fix the fixture and dependency/test matrix. |
| SQLite lifecycle | `completed_at` is retained with `COALESCE` when an experiment is rerun; concurrency uses no explicit WAL/busy timeout. | Timestamp history can be stale, and concurrent API jobs may encounter lock errors. Add lifecycle/concurrency tests. |

## Training and evaluation boundaries

- The CLI/API service currently supports classification workflows. Regression is
  available through the Python `TrainingEngine` API with losses such as MSE, but
  the service explicitly rejects regression configurations.
- Scikit-learn resume is evaluation-only: native estimators are restored, not
  incrementally fitted. This behavior is documented in the CLI implementation but
  must not be presented as continued fitting.
- PyTorch checkpoint evaluation is regression-tested on CPU for MLP via the
  service and CLI, and CNN via the training engine and checkpoint restoration.
  The record-based CNN input limitation above still applies.
- Version 2 PyTorch resume is tested at complete epoch boundaries with fixed
  data and settings, deterministic CPU operations and `num_workers=0`. Mid-epoch
  recovery, worker RNGs, and custom callback state are outside this scope.
  Results can differ across hardware, PyTorch versions and nondeterministic kernels.
- PyTorch MLP/CNN support has been exercised on CPU with synthetic arrays. It has
  not been validated for every input shape, image format, loss, optimizer,
  scheduler, or accelerator combination.
- EvalLab classification calculations passed binary, multiclass, macro, micro,
  weighted, per-class, and confusion-matrix tests. The default positive-label
  behavior should still be reviewed for non-`0/1` label sets.
- The dashboard does not currently chart `val_accuracy`, continues polling after
  terminal job states, and lacks a dedicated `cancelled` badge style.

## Data and dataset boundaries

- ImageFolder metadata quality depends on whether Pillow is installed. The
  header-only fallback cannot provide the same verification or dimensions for all
  formats.
- The API training configuration maps every non-CSV imported dataset to
  `source_type: "json"`. ImageFolder directory paths therefore fail with a
  misleading format error instead of using an image pipeline.
- Dataset build API responses include complete train/validation/test record
  arrays, which can produce unnecessarily large responses.
- No visual annotation platform is implemented; this is intentionally outside the
  current scope.
- Original dataset preservation and safe archive handling are implemented and
  tested, but callers must still respect the configured file-size and file-count
  limits.

## LLM fine-tuning boundaries

- LLM dependencies are optional. PEFT was absent in the audit environment, and the
  installed Transformers/torchvision stack was not a usable real-model test
  environment.
- Only mock-based SFT workflow, formatting, safety, persistence, and export tests
  were run. No real model fine-tuning result is claimed.
- LLM resume, generation/task evaluation, and FastAPI/React exposure are not
  implemented.
- Quantization and mixed precision are restricted by runtime checks. Do not assume
  that CUDA, ROCm, XPU, CPU, or MPS combinations work without a target-machine
  test.
- Hub downloads require explicit source and confirmation settings. Model and
  dataset licensing, attribution, and redistribution terms remain the user's
  responsibility; adapter export does not grant rights to the base model or data.
- No compatibility is claimed for every Hugging Face model, tokenizer, quantization
  method, or accelerator.

## API and dashboard boundaries

- Background training jobs are process-local daemon threads. Active jobs are not
  restored or reconciled after an API restart; persisted experiment history is
  separate from active job state.
- Job cancellation, API resume, experiment comparison UI, an evaluation checkpoint
  picker, export destination selection, and dataset format override are not fully
  implemented.
- The dashboard now reads the flat evaluation report. The [frontend test](apps/web/src/evaluation.test.ts)
  uses a sample response; an end-to-end check against a running API is still required.
- The API's blanket `KeyError -> 404` handler can hide internal bugs as missing
  resources.
- Internal exception messages are returned to clients. This is inappropriate for
  untrusted or remote deployments.

## Storage and security boundaries

- `FilesystemArtifactStore` rejects unsafe identifiers, traversal and redirected
  paths. Use a private local store: these checks cannot prevent concurrent
  directory replacement by another process with write access.
- Checkpoint loading uses pickle/`weights_only=False`. Only trusted local
  checkpoints are safe with the current implementation.
- The dataset path-import API accepts arbitrary absolute host paths. The current
  API must remain localhost-only and trusted until path restrictions and
  authentication/authorization are added.
- SQLite metadata and filesystem artifacts are local-only. No distributed worker,
  Redis, Celery, Kubernetes, or multi-user deployment is provided.
- No Python lockfile or dependency vulnerability-scanning step was found. The
  frontend has a package lockfile, but Python dependency reproducibility is not
  fully locked.

## Packaging, CI, and documentation boundaries

- One wheel bundles the core library, CLI, and API. Base dependencies include
  Typer, which conflicts with the documented independently installable,
  dependency-light core packaging goal.
- The general CI test step installs `dev,api,classic`. A dedicated CPU PyTorch
  step installs `torch` and tests checkpoint evaluation (MLP through the service
  and CLI, CNN through training-engine restoration) and CPU resume across a
  process restart. Other `dl` paths, hardware
  accelerators, and `llm` backends remain skipped or untested in CI.
- Ruff lint and formatting passed. The [collator test](tests/unit/test_llm.py#L316)
  now skips when torch is absent. CI does not exercise that test with torch installed.
- `SPECIFICATION.md` and `ARCHITECTURE.md` still contain planned labels for
  implemented API/frontend components. `IMPLEMENTATION_PLAN.md` contains historical
  test-count/status claims that do not match the current audit run. The CLI
  specification does not document the LLM command group.
- Physical CUDA/ROCm/XPU/MPS compatibility is untested. Mocked hardware reports
  are not a compatibility guarantee.

## Optional cloud execution boundaries

- Normal Sandcovery tests are mocked; no real sandbox, payer, quota, artifact
  transfer, or provider interruption has been validated against the live service.
  `tests/integration/test_cloud_live.py` is skipped unless both explicit live-test
  authorization and confirmation are provided.
- The official Sandcovery SDK requires Python 3.12+, while the core package
  supports Python 3.10+. Cloud execution therefore requires a separate 3.12+
  environment and the optional `cloud` extra.
- Cloud training currently supports local tabular CSV/JSON/JSONL/TXT or in-memory
  data with logistic regression, random forest, and small PyTorch MLP CPU jobs.
  CNN, ImageFolder, GPU/accelerator, mixed-precision, LLM/LoRA, and Hugging Face
  download workloads are not supported.
- Every real cloud create requires a reviewed preflight and explicit cost
  confirmation. Free-hour-only routing is limited to verified `sandworm/2x4`,
  `deny_all`, TTL <= 3600 seconds jobs with sufficient billing balance; otherwise
  creation fails closed. Paid routing and personal provider credentials require
  separate confirmation, and actual provider/payer are rechecked after creation.
  Dependency setup with non-`deny_all` egress currently requires explicit paid
  routing and a positive budget.
- The default `python:3.12` cloud image does not contain TrainKit or ML
  dependencies. Cloud training requires a custom `--image` with those dependencies
  or approved setup commands; no live image compatibility has been validated.
- Cloud job metadata, logs, metrics, and artifacts persist outside sandboxes.
  The worker persists a database copy for checkpoint resume, but cloud jobs do
  not automatically merge their remote experiment records into the local
  `trainkit.db`; use the persisted cloud result/artifact manifest for recovery.
- The API is still intended for a trusted local machine. Cloud input paths are
  workspace-restricted, but authentication and authorization are not provided.

## Safe current usage

For a local demonstration, use a trusted workspace, local CSV data, CPU, and the
classic logistic-regression/random-forest path. Do not load untrusted checkpoints,
expose the API to untrusted networks, or claim v0.1.0 release readiness until the
blockers in [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) are cleared.
