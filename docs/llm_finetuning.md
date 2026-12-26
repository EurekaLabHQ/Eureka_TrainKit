# LLM supervised fine-tuning

## Scope and architecture

Eureka TrainKit has an optional `trainkit.llm` package for causal-LM supervised
fine-tuning. It is deliberately separate from the classification-oriented
`TrainingEngine`; both backends use the core `TrainingResult` and
`TrainingEvent` contracts.

The execution path is:

```text
validated SFT config
  -> runtime hardware and memory check
  -> local or explicitly confirmed dataset loading
  -> tokenizer and prompt/completion formatting
  -> local model loading and PEFT LoRA wrapper
  -> Transformers Trainer
  -> checkpoint directories and final adapter directory
  -> SQLite experiment metadata and filesystem artifacts
```

`HuggingFaceRuntime` is the only adapter that imports Torch, Transformers,
Datasets, or PEFT. Tests inject a fake runtime, so the orchestration and
persistence tests do not download a model.

## Installation

```bash
pip install -e ".[llm]"
```

The `llm` extra includes Torch, Transformers, Datasets, PEFT, Accelerate, and
psutil. `bitsandbytes` is intentionally separate because it is platform and
CUDA-version specific. Install it only after checking the exact NVIDIA driver,
CUDA, PyTorch, and bitsandbytes compatibility matrix.

## Configuration

See `examples/llm_finetuning/config.example.yaml` for a complete local-only
configuration. The main sections are:

| Section | Purpose |
| --- | --- |
| `model` | Local path or Hub causal-LM source, revision, dtype, remote-code opt-in |
| `tokenizer` | Optional separate tokenizer source and padding side |
| `dataset` | Local CSV/JSON/JSONL, in-memory records, or explicitly confirmed Hub dataset |
| `formatting` | Prompt/completion columns, chat column, system prompt, maximum sequence length |
| `training` | Epochs, batch size, gradient accumulation, learning rate, warmup, seed, precision |
| `lora` | PEFT rank, alpha, dropout, target modules, bias and task type |
| `hardware` | Device request, required fallback behavior, memory estimate and safety margin |
| `quantization` | Explicit 8-bit or 4-bit request |
| `checkpoint` | Trainer checkpoint strategy and retention |
| `output_dir` | Training logs, checkpoints, and final adapter directory |

Configuration validation rejects unknown fields, invalid ratios, mutually
exclusive precision modes, ambiguous dataset sources, and unsafe download
requests.

### Download confirmation

No model or dataset download is implicit:

1. Sources default to `local_files_only: true`.
2. A model Hub download requires `model.local_files_only: false` **and**
   top-level `allow_download: true`.
3. A Hub dataset additionally requires `dataset.source_type: hf`,
   `dataset.local_files_only: false`, and the same explicit confirmation.
4. `allow_download: true` alone does not switch sources from local-only to Hub.
5. `trust_remote_code: true` is a separate explicit opt-in and is never enabled
   by default.

The loader reports a structured `llm_download_confirmation_required` or
configuration error instead of silently fetching large files.

### Memory and device checks

Before model weights are loaded, the backend resolves actual runtime hardware
and checks available memory. Provide `hardware.estimated_training_memory_bytes`
as a conservative estimate for the complete training workload. The requested
memory is multiplied by `memory_safety_margin`.

- Missing estimate: `llm_memory_estimate_required`.
- Unknown available-memory API: `llm_memory_unavailable`.
- Insufficient memory: `llm_insufficient_memory`.
- `hardware.allow_unverified_memory: true` explicitly accepts an unverified
  memory risk and emits a warning in the run metadata.
- An unavailable optional accelerator falls back to CPU only when
  `hardware.required` is false. Quantization and unsupported precision requests
  are reported rather than silently ignored.

The following combinations are rejected with structured errors:

| Request | Result |
| --- | --- |
| 8-bit/4-bit quantization on CPU, ROCm, XPU, or MPS | `llm_unsupported_quantization` |
| Quantization without bitsandbytes on CUDA | `llm_quantization_dependency_missing` |
| `fp16` on a non-CUDA resolved device | `llm_unsupported_mixed_precision` |
| `bf16` on an unverified device | `llm_unsupported_mixed_precision` |

These are safety checks, not a claim that every CUDA model or driver
combination works. Physical accelerator validation remains a separate phase.

## Dataset formatting

Prompt/completion records use configurable column names:

```json
{"prompt": "Question: ...", "completion": "Answer: ..."}
```

Chat records use a `messages` list with string `role` and `content` fields. The
final message is the training completion; preceding messages are prompt
context. When a tokenizer chat template provides an unambiguous prefix split,
it is used. Otherwise a deterministic role/content fallback is used rather
than guessing labels.

Prompt labels are `-100`, so loss is computed only on completion tokens. The
collator pads labels with `-100` as well. Truncation preserves completion tokens
when possible and rejects records with no trainable completion.

Local CSV, JSON, and JSONL files are read through Hugging Face Datasets. In-
memory records are useful for tests and small Python workflows. Original input
files are never modified.

## Python and CLI usage

```python
from trainkit.llm import LLMFineTuningEngine, load_llm_config

config = load_llm_config("examples/llm_finetuning/config.example.yaml")
engine = LLMFineTuningEngine(config)
result = engine.train()
print(result.final_metrics)
engine.export_adapter("./exported-adapter")
```

```bash
trainkit llm models
trainkit llm validate --config config.yaml
trainkit llm finetune --config config.yaml
trainkit llm export EXPERIMENT_ID --output ./exported-adapter
```

The service persists the full SFT configuration, dataset provenance, training
logs, metrics, checkpoint associations, and adapter directory in SQLite and the
local artifact store. Inline records are written once to the dataset artifact;
SQLite config/checkpoint metadata stores their count and artifact reference
instead of duplicating the records. Export copies only the PEFT adapter and tokenizer; it
does not merge or export a full base model by default. Export refuses to
overwrite a non-empty destination.

## Licensing considerations

Fine-tuning does not transfer ownership or grant redistribution rights for the
base model or dataset. Before sharing an adapter, dataset, logs containing
examples, or derived weights:

- Inspect the base model's license and model-card terms, including attribution,
  commercial-use, and redistribution conditions.
- Inspect every dataset's license and terms of use, including privacy,
  consent, and redistribution restrictions.
- Determine whether the adapter contains or reveals protected training data or
  model weights; adapter-only export reduces but does not eliminate this risk.
- Do not merge or redistribute base-model weights unless the base license
  explicitly permits it.
- Keep license notices and provenance with exported artifacts. The export
  metadata includes a reminder, but it is not legal advice.

## Verification and limitations

The repository includes mock-based integration tests for the complete workflow,
SQLite restart/export, formatting, download refusal, memory checks, quantization
rejection, and export safety. No large model is downloaded by the tests.

Current limitations:

- LLM checkpoint resume is not implemented; use a new fine-tuning run or the
  saved adapter for inference.
- EvalLab classification metrics are not applicable to causal-LM SFT. Training
  loss and adapter artifacts are recorded instead; generation quality evaluation
  is not yet implemented.
- The existing web dashboard's classification training workflow does not expose
  the LLM backend yet.
- No compatibility claim is made for every Hugging Face model, tokenizer,
  quantization method, or accelerator. Validate the exact local artifacts and
  hardware before production use.
