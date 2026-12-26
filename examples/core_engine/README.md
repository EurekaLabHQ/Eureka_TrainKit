# Core engine example

This example loads `pipeline.yaml`, validates a six-section `CoreConfig`, and
runs the local pipeline with in-memory adapters. It demonstrates the public
Python API without implementing a real ML trainer.

```bash
python examples/core_engine/run_pipeline.py
```

The event stream shows `VALIDATING → PREPARING → RUNNING → EVALUATING →
COMPLETED`, progress notifications, and the final accuracy metric. The demo
hardware adapter intentionally supports CPU only.

To use the API directly:

```python
from trainkit.core import PipelineAdapters, PipelineOrchestrator, load_yaml_config

config = load_yaml_config("examples/core_engine/pipeline.yaml")
pipeline = PipelineOrchestrator(config, adapters)
pipeline.subscribe(lambda event: print(event.to_dict()))
result = pipeline.run()  # failed/cancelled results contain structured errors
```
