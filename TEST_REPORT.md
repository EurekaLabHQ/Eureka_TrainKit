# Eureka TrainKit v0.1.0 Test and Integration Audit Report

## Current CI snapshot — 2026-12-27 (UTC)

[Main CI run 52071617593](https://github.com/EurekaLabHQ/Eureka_TrainKit/actions/runs/52071617593)
passed on [`32ccb8c`](https://github.com/EurekaLabHQ/Eureka_TrainKit/commit/32ccb8cb66107a36cfa34cf580060703955cadc1).
**v0.1.0 remains blocked.** See the [release checklist](RELEASE_CHECKLIST.md)
for outstanding findings and [known limitations](KNOWN_LIMITATIONS.md) for the
supported scope.

| Ubuntu CI check | Result |
| --- | --- |
| [Python 3.12](https://github.com/EurekaLabHQ/Eureka_TrainKit/actions/runs/52071617593/job/161007533911) with `dev,api,classic` | **348 passed, 14 skipped, 2 warnings**. Ruff lint and format passed (139 files already formatted). |
| CPU PyTorch checkpoint evaluation | **6 passed** in a separate step after installing torch. This covers checkpoint evaluation only. |
| [Frontend, Node.js 20](https://github.com/EurekaLabHQ/Eureka_TrainKit/actions/runs/52071617593/job/161007534253) | **16 tests passed in 3 files**. ESLint, TypeScript, Prettier and production build passed. |

The [collator test](tests/unit/test_llm.py#L316) now uses `pytest.importorskip("torch")`.
CI recorded a skip when torch was absent. The later checkpoint step did not
rerun the collator. CI also leaves live cloud testing disabled and does not
establish that the ImageFolder fixture works with Pillow installed.

## Historical audit — 2026-12-26 (UTC)

All results below describe the original Windows audit. The failure counts,
reproductions and coverage gaps are preserved as evidence from that date.

### Environment

| Component | Version / condition |
| --- | --- |
| OS | Windows, Git Bash test runner |
| Main Python | 3.14.8 |
| Fresh install Python | 3.14.8 and 3.12.10 virtual environments |
| Node / npm | 24.21.0 / 11.19.0 |
| Main ML packages | torch 2.14.1+cpu, numpy 2.4.6, scikit-learn 1.9.1 |
| Main LLM packages | Transformers 5.19.0 present; PEFT absent |
| Fresh classic environment | `dev,api,classic` extras; no torch, Transformers, Datasets, or PEFT |

The main environment has a globally installed `langsmith` pytest plugin with a
missing `uuid_utils` dependency. Tests were therefore run with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. This is an environment/plugin issue, not a
TrainKit test result.

### Automated checks

| Check | Command / scope | Result |
| --- | --- | --- |
| Main Python suite | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/unit tests/integration tests/e2e -q` | **259 passed, 1 failed**. Failure: `tests/unit/test_data_hub.py::test_import_image_folder` (`first["width"] == 1` received `None`). |
| Fresh classic-only Python suite | Same pytest selection using `/tmp/trainkit-audit-venv` | **254 passed, 1 failed, 5 skipped**. Failure: `test_collator_pads_labels_with_ignore_index` imports torch without an `importorskip`; skips are torch-dependent integration/E2E tests. |
| Normal pytest startup | `python -m pytest --collect-only -q` | **Failed before collection** because the global langsmith plugin cannot import `uuid_utils`. |
| Ruff lint | `ruff check .` | **Passed**. |
| Ruff format | `ruff format --check .` | **Failed: 8 files would be reformatted**. |
| Frontend unit tests | `npm --prefix apps/web test` | **4 tests passed in 2 files**. |
| Frontend typecheck | `npm --prefix apps/web run typecheck` | **Passed**. |
| Frontend ESLint | `npm --prefix apps/web run lint` | **Passed**. |
| Frontend Prettier | `npm --prefix apps/web run format:check` | **Passed**. |
| Frontend production build | `npm --prefix apps/web run build` | **Passed; 643 modules transformed**. |
| Fresh editable install | `pip install -e '.[dev,api,classic]'` in Python 3.14 and 3.12 venvs | **Passed in both environments**. |
| Wheel build | `pip wheel --no-deps .` | **Passed**; wheel contains `trainkit`, `trainkit_cli`, and `trainkit_api`. |
| Fresh CLI smoke | `trainkit --help`, `trainkit init`, `trainkit model list --json` | **Passed** in the isolated environment. |
| Fresh API smoke | FastAPI `TestClient`: health, CSV import, classic training job, evaluation | **Passed after polling the asynchronous job to completion**; evaluation returned HTTP 200 with flat evaluation fields. |

#### Ruff format failures

- `apps/cli/src/trainkit_cli/app.py`
- `docs/evaluation.md`
- `packages/trainkit/src/trainkit/evaluation/backend.py`
- `packages/trainkit/src/trainkit/evaluation/metrics.py`
- `packages/trainkit/src/trainkit/experiments/manager.py`
- `packages/trainkit/src/trainkit/experiments/service.py`
- `packages/trainkit/src/trainkit/storage/sqlite.py`
- `tests/integration/test_experiment_history.py`

### Focused reproductions

These were ad hoc read-only audit scripts using temporary directories. They are
not new repository tests and did not modify implementation files.

| Finding | Observed result |
| --- | --- |
| PyTorch evaluate after a successful MLP training run | `TypeError: trainkit.models.pytorch.create_torch_model() got multiple values for keyword argument 'num_classes'`. |
| Default BCE with two-class labels | `TrainingError: shape '[4, 2]' is invalid for input of size 4`. |
| Explicit `feature_columns=["a", "target"]` | Encoder returned `[[1.0, 0.0]]` with label `0`; the target value was included as a feature. |
| `TrainingEngine(config=TrainingConfig(device="cuda"))` | Converted engine device was `cpu`. |
| Two checkpoint associations named `final.pt` | SQLite returned one row for run 2; run 1's association was replaced. |
| Artifact name `../escaped.txt` | Saved path was outside the experiment directory. |
| Uninterrupted two-epoch MLP vs one epoch plus checkpoint resume | Epoch-two losses differed (`0.7244900315999985` vs `0.7253136336803436`); combined histories were not equal. |
| Source CSV changed after training | `_config_records` returned the replacement records (`100`, `200`, ...), demonstrating source re-reading. |
| CNN through the record-based service with flat two-feature rows | `TrainingError: CNN input must have shape (N, C, H, W) or (N, H, W)`. |
| Real `HuggingFaceRuntime.save_adapter` called twice for one adapter directory | Second call raised `LLMTrainingError` with code `llm_adapter_output_exists`. |
| Distribution version lookup in fresh install | `eureka-trainkit` was `0.1.0`, but `_trainkit_version()` returned `unknown` because it queries `trainkit`. |
| API evaluation response vs dashboard expectation | Response contained `evaluation.accuracy`, `labels`, `confusion_matrix`, and `per_class` directly; the dashboard reads `evaluation.details`. |

### Audit category results

| # | Category | Result and evidence |
| --- | --- | --- |
| 1 | Architecture consistency | **Partial.** Core interfaces are shared by CLI/API/services, but packaging combines deployables and several documents still describe implemented components as planned. |
| 2 | Python packaging | **Partial.** Fresh installs and wheel build passed. The single wheel bundles core, CLI, and API; base dependencies include Typer; no Python lockfile or vulnerability scan was found. |
| 3 | CLI functionality | **Partial.** Classic command/E2E workflows passed. PyTorch evaluate is broken and untested; LLM CLI coverage is mock-based. |
| 4 | API functionality | **Partial.** Classic REST/background-job smoke passed. Evaluation schema, ImageFolder training mapping, missing cancellation/resume endpoints and comparison UI, and security issues remain. |
| 5 | Frontend integration | **Fail for evaluation.** All static checks/builds passed, but the evaluation screen consumes the wrong response shape. Other UI gaps are listed in `KNOWN_LIMITATIONS.md`. |
| 6 | Dataset processing | **Fail for release.** Most format/cleaning/archive tests passed. ImageFolder fails with Pillow; the API maps every non-CSV dataset to `source_type: json`; explicit feature leakage is possible. |
| 7 | Traditional ML training | **Pass within tested scope.** Logistic regression/random forest synthetic CPU classification and checkpoint restore tests passed. This does not establish broader task/model coverage. |
| 8 | PyTorch training | **Fail.** MLP training itself passed, but evaluate, default BCE, service CNN input, and exact resume reproducibility have confirmed defects. |
| 9 | LLM fine-tuning | **Not validated.** Mock workflow, configuration safety, and export tests passed. No real model/PEFT run was possible; LLM resume, generation evaluation, and dashboard/API exposure are unfinished. |
| 10 | Checkpoint recovery | **Fail.** Basic restore tests passed, but PyTorch evaluate fails, checkpoint history is overwritten, loader state is not fully restored, and source data can change. |
| 11 | Evaluation accuracy | **Core calculations pass; integration fails.** Binary/multiclass and averaging tests passed. API/frontend details are disconnected. |
| 12 | Experiment persistence | **Fail for reproducibility.** Basic SQLite restart tests passed. Checkpoint associations, source snapshot use, version metadata, and some lifecycle timestamps are defective. |
| 13 | Hardware detection | **Partial.** CPU fallback and mocked CUDA/ROCm/XPU/MPS capability tests passed. No physical accelerator was tested; Python API device propagation is defective. |
| 14 | Error handling | **Partial.** Structured TrainKit errors and CLI exit codes are covered. API `KeyError -> 404`, internal exception disclosure, and some unsupported combinations produce confusing errors. |
| 15 | Security and dependencies | **Fail for untrusted/remote use.** Artifact traversal, unsafe deserialization, arbitrary host paths, and missing CI dependency coverage are present. Localhost trusted use is the only supportable boundary. |

### Important coverage gaps

- No real Hugging Face model or PEFT fine-tuning run was executed.
- No physical CUDA, ROCm, Intel XPU, or MPS device was tested.
- No concurrent API training-job stress test was performed; SQLite WAL/busy-timeout
  behavior remains unverified.
- Existing E2E coverage tests sklearn evaluate and PyTorch resume, but not PyTorch
  evaluate, default BCE, CNN-through-service, or multi-run checkpoint history.
- The fresh CI-like install omits `dl` and `llm`, so its skips are not evidence of
  optional-backend correctness.
- No untrusted-checkpoint or remote API security test was performed; the findings
  are based on direct code paths and local reproductions.

### Release conclusion

The passing classic workflow and frontend build are useful signals, but they do
not satisfy the mandatory MVP acceptance criteria. The release remains blocked as
detailed in [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).
