# LLM fine-tuning examples

**Status: planned — Phase 5 of `IMPLEMENTATION_PLAN.md`.**

Planned example: fine-tune a small Hugging Face model for text classification
using PEFT (LoRA), with the `[dl]` extra installed:

```bash
pip install -e ".[dl]"
etk run configs/examples/llm_finetuning_example.json
```

No fine-tuning functionality is implemented yet; this directory intentionally
contains no placeholder code.
