# DatasetBuilder example

Run the reproducible stratified split demonstration:

```bash
python examples/data_builder/run_builder.py
```

The example uses only standard-library records and the installed TrainKit
package. It prints exact partition counts, class balance, integrity/leakage
reports, and version metadata. Versions are in memory unless a
`version_root` or DataHub is supplied; see [docs/data.md](../../docs/data.md).
