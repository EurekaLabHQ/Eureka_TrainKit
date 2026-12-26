# DataHub and DataCleaner example

Runnable walkthrough of the local dataset modules:

- `data/people.csv` — CSV with a missing value, a duplicate row, and messy whitespace
- `data/events.jsonl` — JSONL with a malformed line and a duplicate record
- `data/notes.txt` — plain-text lines
- `cleaning/standard.yaml` — normalize, drop missing, drop duplicates
- `cleaning/fill_missing.yaml` — normalize and fill missing values

## Run

```bash
python examples/data_hub/run_data_hub.py
```

The script imports `data/people.csv` into a hub at
`examples/data_hub/.example-workspace/data_hub/`, prints an inspection,
projects a cleaning run without writing anything, then writes a processed
version with its cleaning config and quality report. The original import is
left untouched.

## CLI equivalent

```bash
export ETK_DATA_HUB=examples/data_hub/.example-workspace/data_hub

etk data import examples/data_hub/data/people.csv --name people-sample
etk data list
etk data inspect examples/data_hub/data/people.csv
etk data validate examples/data_hub/data/events.jsonl
etk data clean <dataset_id> --config examples/data_hub/cleaning/standard.yaml
etk data clean <dataset_id> --config examples/data_hub/cleaning/standard.yaml --validate-only
```

See [docs/data.md](../../docs/data.md) for the full API and safety guarantees.
