# LLM fine-tuning example

The optional `trainkit.llm` backend implements LoRA supervised fine-tuning with
Hugging Face Transformers, Datasets, and PEFT. It returns the shared
`TrainingResult` and emits shared `TrainingEvent` objects.

**Verification status:** the complete workflow is covered by mock-based tests;
no physical accelerator or third-party model compatibility is claimed. The
example below is a configuration template, not a downloaded model bundle.

## Install

```bash
pip install -e ".[llm]"
```

Use a local causal language model directory. Replace `model.source` in
`config.example.yaml` with that directory. The supplied
`data.example.jsonl` contains prompt/completion records.

## Validate and train

```bash
trainkit llm validate --config examples/llm_finetuning/config.example.yaml
trainkit llm finetune --config examples/llm_finetuning/config.example.yaml
trainkit llm export EXPERIMENT_ID --output ./exported-adapter
```

The Python API is also available:

```python
from trainkit.llm import LLMFineTuningEngine, load_llm_config

config = load_llm_config("examples/llm_finetuning/config.example.yaml")
result = LLMFineTuningEngine(config).train()
print(result.final_metrics)
print(result.metadata["adapter_dir"])
```

## Offline and memory safety

- Model and dataset sources default to `local_files_only: true`.
- A Hub source additionally requires `source_type: hf` for datasets,
  `local_files_only: false`, and top-level `allow_download: true`. Setting only
  one of these flags is rejected or remains offline; no large model is fetched
  implicitly.
- Set `hardware.estimated_training_memory_bytes` to a conservative estimate for
  the model, sequence length, and batch shape. The checker applies
  `memory_safety_margin` and fails before loading weights when memory is
  insufficient or unknown. `allow_unverified_memory: true` is an explicit risk
  acceptance, not a default.
- Quantization is rejected on CPU, ROCm, XPU, and MPS. The code only attempts
  8-bit/4-bit bitsandbytes loading on resolved NVIDIA CUDA and requires the
  separate `bitsandbytes` package. Test the exact model/driver combination
  before relying on it.

Prompt tokens are masked with label `-100`; completion tokens are trained.
Chat records use all but the final message as context when a safe template
split is available, with a deterministic fallback otherwise.

## Licensing

Adapter export does not merge or redistribute base-model weights. Before
sharing an adapter, dataset, or derived model, verify the base-model and
dataset licenses, attribution requirements, and redistribution terms. See
[the LLM guide](../../docs/llm_finetuning.md#licensing-considerations).

## Current limitations

LLM resume and generation-based EvalLab metrics are not implemented yet; SFT
records training loss and adapter artifacts. The existing classification
`train`, `evaluate`, and dashboard workflows remain separate. See the guide for
the full compatibility and verification statement.
