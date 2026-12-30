# Eureka TrainKit v0.1.0 Release Checklist

Original audit: 2026-12-26 (UTC). Status updated: 2026-12-30 (UTC).

## Decision

**BLOCKED — do not recommend the v0.1.0 release.**

[Main CI run 52071617593](https://github.com/EurekaLabHQ/Eureka_TrainKit/actions/runs/52071617593)
passed both jobs. The [test report](TEST_REPORT.md) records the exact counts and
scope at `32ccb8c`. The updated status below also covers subsequent fixes. The original findings and
clearance criteria are retained below for traceability.

## Current blocker status — 2026-12-30

| Audit IDs | Status and evidence |
| --- | --- |
| RB-01 | Addressed for CPU checkpoint evaluation by [#12](https://github.com/EurekaLabHQ/Eureka_TrainKit/pull/12) and [#14](https://github.com/EurekaLabHQ/Eureka_TrainKit/pull/14). Six regression tests passed, including CLI evaluation. |
| RB-03 | [#9](https://github.com/EurekaLabHQ/Eureka_TrainKit/pull/9) rejects explicit target features with [regression coverage](tests/integration/test_target_feature_validation.py). |
| RB-07 | [#14](https://github.com/EurekaLabHQ/Eureka_TrainKit/pull/14) enforces artifact containment with [storage tests](tests/unit/test_storage.py). Keep the local store private. |
| RB-06 | **Partial.** [#11](https://github.com/EurekaLabHQ/Eureka_TrainKit/pull/11) corrected the dashboard response mapping. Verify the complete API-to-UI flow end to end. |
| RB-08 | **Partial.** [#13](https://github.com/EurekaLabHQ/Eureka_TrainKit/pull/13) requires trusted local checkpoint loading. Restrict API host paths and sanitize errors before broader deployment. |
| RB-10 | **Partial.** The optional collator guard works and Ruff passes. Verify ImageFolder with Pillow and run the optional dependency matrix for the claimed scope. |
| RB-04 | Run-scoped associations and artifact copies. [Migration tests](tests/integration/test_experiment_history.py) cover legacy rows; [CPU tests](tests/integration/test_checkpoint_evaluation.py) cover resume, restart and historical selection. |
| RB-05 | Local classifiers reuse verified splits and the saved encoder. [Snapshot tests](tests/integration/test_dataset_snapshots.py) cover changed/deleted CSVs, inline records, corruption and legacy migration. [CPU tests](tests/integration/test_checkpoint_evaluation.py) verify lineage across resume and historical evaluation. |
| RB-02 | **Open.** Default BCE remains unresolved. |
| RB-12 | Addressed for deterministic CPU training at epoch boundaries (`num_workers=0`). [Resume tests](tests/integration/test_pytorch_resume.py) compare four epochs with two plus two across a fresh Python process, including shuffle order, losses, parameters, optimizer, scheduler and early stopping. [Service tests](tests/integration/test_checkpoint_evaluation.py) cover version 1 compatibility. |
| RB-09, RB-11, RB-13 | **Open.** LLM validation and output isolation, record-based CNN input and device propagation still require clearance. |

Physical accelerator compatibility remains unverified. The conditions at the end
of this checklist still apply.

## Historical audit — 2026-12-26 (UTC)

### Scope and evidence

The audit covered the working tree, including the existing uncommitted LLM
increment. It reviewed architecture, packaging, CLI, FastAPI, React, datasets,
traditional ML, PyTorch, LLM fine-tuning, checkpoint recovery, evaluation,
SQLite/filesystem persistence, hardware detection, error handling, security, and
dependencies.

Primary evidence is recorded in [TEST_REPORT.md](TEST_REPORT.md). Current known
limitations and unsupported combinations are recorded in
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

### Mandatory MVP acceptance criteria

| Area | Required outcome | Audit result | Evidence |
| --- | --- | --- | --- |
| Repository and packaging | Clean monorepo; installable Python package; frontend configuration | **Partial** | Fresh Python 3.14 and 3.12 editable installs passed. One wheel contains core, CLI, and API packages; base dependencies include Typer. |
| Core engine | Validated configuration, adapter interfaces, pipeline states, events | **Pass with audit caveats** | Core tests passed; device propagation has an additional defect listed below. |
| Unit, integration, and E2E tests | Basic tests pass in the declared environment | **Fail** | Main run: 259 passed, 1 failed. Fresh classic-only run: 254 passed, 1 failed, 5 skipped. |
| DataHub and DataCleaner | Supported formats, immutable originals, quality reports, safe archives | **Fail for release** | Most tests passed, but the ImageFolder test fails with Pillow installed; API ImageFolder training mapping is incorrect. |
| DatasetBuilder | Splitting, seeds, stratification, versions, leakage checks | **Pass with a service-path defect** | Builder tests passed. Explicit `feature_columns` can include the target column in the training service. |
| Traditional ML | Logistic regression and random forest classification | **Pass for tested CPU classification scope** | Synthetic CPU integration and CLI workflows passed. This is not a claim of broader model or task coverage. |
| PyTorch training | MLP/CNN training, checkpointing, evaluation, resume | **Fail** | PyTorch evaluation crashes; default BCE crashes; CNN through the record-based service fails; resumed batch order is not reproducible. |
| EvalLab | Classification metrics and averaging | **Pass for calculations; fail for UI integration** | Metric tests passed. The API/frontend evaluation response shapes disagree. |
| Experiment management | Persistent records, metrics, logs, dataset versions, checkpoints, comparison | **Fail** | SQLite persistence works for basic records, but checkpoint associations are overwritten and resume/evaluation re-read mutable source files. |
| CLI | Official command groups and shared services | **Partial** | Classic CLI E2E tests passed. PyTorch evaluate is not covered and fails; LLM commands are mock-tested only. |
| FastAPI | Real project, dataset, training, experiment, evaluation, and WebSocket endpoints | **Partial** | Classic API smoke passed. Evaluation schema, ImageFolder mapping, missing lifecycle operations, and security findings remain. |
| React dashboard | Real backend integration and useful evaluation/training screens | **Fail for evaluation screen** | TypeScript, ESLint, Prettier, Vitest, and production build passed. Evaluation details are read from the wrong response shape. |
| LLM fine-tuning | Optional Transformers/Datasets/PEFT LoRA SFT with safety checks | **Not validated for release** | Mock tests passed, but PEFT was absent and no real model run was possible. Real runtime output-directory collision was reproduced. |
| Hardware detection | Runtime capability reporting and CPU fallback | **Partial** | Mocked CPU/CUDA/ROCm/XPU/MPS tests passed. No physical accelerator compatibility claim is supported. |
| Error handling and security | Structured errors; safe local artifact and checkpoint handling | **Fail** | Artifact traversal, unsafe deserialization, unrestricted host paths, and internal exception disclosure are present. |
| CI and documentation | Repeatable checks and accurate release documentation | **Fail** | CI omits `dl` and `llm`; Ruff format check fails; several documents contain stale status/count claims. |

### Original release-blocking findings

| ID | Severity | Finding | Required clearance |
| --- | --- | --- | --- |
| RB-01 | High | `TrainKitService.evaluate` cannot restore a PyTorch checkpoint: `num_classes` is passed twice. Reproduced with `TypeError: ... got multiple values for keyword argument 'num_classes'`. | Fix `PyTorchModelAdapter.initialize`/checkpoint restoration and add a PyTorch evaluate E2E test. |
| RB-02 | High | Default binary classification with `loss="binary_cross_entropy"` creates two logits and fails reshaping targets. Reproduced as `TrainingError: shape '[4, 2]' is invalid for input of size 4`. | Make loss/model-output validation consistent and test BCE with default binary labels. |
| RB-03 | High | Explicit `dataset.feature_columns` may include the target column, silently leaking labels into features. Reproduced with an encoded row containing the target value. | Reject the target in explicit feature lists and add service-level leakage tests. |
| RB-04 | High | Checkpoint history is not append-only. `UNIQUE(experiment_id, name)` plus upsert replaces earlier runs; artifact copying also reuses names. Reproduced with one retained row for two runs. | Namespace checkpoints by run or make associations append-only; preserve every run's artifacts and selection metadata. |
| RB-05 | High | Resume/evaluation re-read the original source file instead of the persisted dataset copy. Changing the CSV after training changed subsequent records. | Use the persisted immutable dataset/version for resume and evaluation; add a source-mutation regression test. |
| RB-06 | High | API returns flat `EvalLabResult` details while `EvaluationCenterPage.tsx` reads `result.evaluation.details`; confusion-matrix and per-class panels stay empty. | Align the API contract and frontend type, and add an API-to-UI contract test. |
| RB-07 | High security | `FilesystemArtifactStore` does not sanitize `../` names or experiment IDs. A direct save wrote outside the experiment directory. | Enforce resolved-path containment for every public filesystem method and add traversal tests. |
| RB-08 | High security | Checkpoint loading uses `pickle` and `torch.load(weights_only=False)`; the API also accepts arbitrary absolute host paths and returns internal exception messages. | Reject untrusted checkpoints or implement safe loading; restrict API paths and sanitize errors. Document localhost-only trust until then. |
| RB-09 | High for LLM scope | LLM fine-tuning is only mock-tested; PEFT was unavailable and no real model run was performed. The real adapter saver also rejects a second run using the same output directory. | Run a tiny local-model/PEFT integration test in a declared environment and namespace checkpoint/adapter outputs per run, or explicitly exclude LLM from the MVP and mark it incomplete. |
| RB-10 | Medium, release-blocking tests | The main suite has an ImageFolder failure; the fresh classic-only suite has an unguarded torch-dependent collator test failure. CI installs neither `dl` nor `llm`. | Fix the PNG fixture/dependency declaration and optional-test guards; run CI jobs with the required extras. |
| RB-11 | Medium | CNN is advertised by the CLI service, but flat record features can fail with `CNN input must have shape (N, C, H, W) or (N, H, W)`. Reproduced through `TrainKitService.start`. | Either support a documented image pipeline or reject/withhold CNN in the record-based service until supported. |
| RB-12 | Medium | PyTorch resume does not reproduce uninterrupted training: the DataLoader generator state is not checkpointed. A two-epoch uninterrupted run and a checkpoint/resume run produced different epoch-two losses. | Persist/restore loader and early-stopping state, and add an uninterrupted-vs-resumed equivalence test. |
| RB-13 | Medium | Core `TrainingConfig.device` is dropped during conversion to `TrainingEngineConfig`; requesting CUDA produced `device == "cpu"`. | Propagate the device explicitly and test Python API hardware selection. |

## Conditions for a future release recommendation

1. Close RB-01 through RB-13 with regression tests, or explicitly narrow and document
   the MVP scope without claiming the affected functionality.
2. Make the complete Python suite pass in a clean environment, including the
   optional dependency jobs that are required for the claimed feature set.
3. Add a real small-model LLM integration test if LLM fine-tuning is part of v0.1.0;
   otherwise label it as not implemented for this release.
4. Validate the evaluation API/frontend contract with a real end-to-end test.
5. Complete the security review for the intended deployment boundary. Do not expose
   the current API to untrusted networks.
6. Run physical CUDA/ROCm/XPU/MPS tests before making any hardware compatibility
   claim; mocked detection is not physical validation.
7. Refresh `README.md`, `SPECIFICATION.md`, `ARCHITECTURE.md`, and
   `IMPLEMENTATION_PLAN.md` so status, commands, and test counts match the code.
8. Repeat fresh installation, CLI/API smoke tests, frontend checks, and the full
   test matrix after remediation.
