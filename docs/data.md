# DataHub and DataCleaner

Local dataset import, inspection, validation, and configurable cleaning for
Eureka TrainKit. The modules live in `packages/trainkit/src/trainkit/data/`
and have no dependency on FastAPI or React, so the CLI, API, and core engine
share the same interfaces.

## Design guarantees

- **Originals are never modified.** Import copies the source into the hub;
  cleaning always writes a new processed version. Validation-only runs write
  nothing at all.
- **Processed versions are explicit.** Every cleaning run that writes data
  creates `versions/<version_id>/` with the processed data, the exact
  cleaning config, a before/after quality report, and metadata.
- **Safety limits are enforced before reading.** File size, archive size,
  extracted size, file count, and record count limits default to 100 MiB,
  200 MiB, 500 MiB, 10,000 files, and 1,000,000 records.
- **Archives are extracted manually.** ZIP and tar archives are never
  extracted with `extractall`: member paths are checked for traversal,
  absolute paths, and drive paths; links, non-regular members, encrypted
  entries, and duplicate paths are rejected; bytes are copied with exclusive
  creation while enforcing limits on actual written bytes.

## Supported formats

| Format | Input | Record representation |
| ------ | ----- | --------------------- |
| CSV | `.csv` file or directory with one CSV | one dict per row (values are strings) |
| JSON | `.json` array, object, `{"records": [...]}`, or column-oriented object | one dict per item |
| JSONL | `.jsonl`/`.ndjson` | one dict per line; invalid lines become flagged records |
| TXT | `.txt`/`.text` | one `{"text": line}` record per line |
| ImageFolder | directory of images (`.png`, `.jpg`, `.gif`, `.bmp`, `.webp`, `.tif`) | one record per image with path, label, dimensions, size, SHA256 |

ZIP (`.zip`) and tar (`.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`) archives
are accepted anywhere a data source is accepted; their contents are extracted
safely and then detected like a directory.

Malformed rows (ragged CSV rows, invalid JSONL lines, unreadable images) are
flagged with `_malformed`/`_error` fields and reported as `malformed_record`
issues instead of aborting the import. Fatal parse errors (invalid JSON,
missing CSV header, duplicate CSV columns) raise `DataValidationError`.

## Hub layout

```
<hub>/
  <dataset_id>/
    metadata.json            # immutable dataset metadata + checksum
    original/                # preserved copy of the imported source
      data.csv               #   (or the archive + extracted/ for archives)
    versions/
      <version_id>/
        data/data.csv        # processed data (image folders keep their tree)
        cleaning_config.json # exact config used
        quality_report.json  # before/after statistics and issues
        metadata.json        # version metadata + checksum
```

## Python API

```python
from trainkit.data import DataCleaner, DataHub

hub = DataHub("data_hub")  # or DataLimits(...)/keyword overrides
dataset = hub.import_dataset("people.csv", name="people")
hub.list_datasets()
hub.get_dataset(dataset.dataset_id)
hub.read_dataset(dataset.dataset_id)  # DatasetData: records, files, issues

report = hub.validate_source("events.jsonl")  # read-only validation, never raises for bad data
info = hub.inspect_source("people.csv")  # fields, field_types, labels, preview

cleaner = DataCleaner(hub)
projected = cleaner.validate_dataset(dataset.dataset_id, "cleaning/standard.yaml")
result = cleaner.clean_dataset(dataset.dataset_id, "cleaning/standard.yaml")
print(result.quality_report.before.records, "->", result.quality_report.after.records)
print(result.version.root)  # processed version directory
```

In-memory helpers are available for tests and streaming use:
`cleaner.detect_missing`, `detect_duplicates`, `detect_malformed`,
`normalize_records`, `clean_records`, and `validate_records`.

## Cleaning configuration

YAML or JSON, validated by Pydantic:

```yaml
operations: [normalize, drop_missing, drop_duplicates]  # ordered, no repeats
columns: [age]            # optional: limit missing-value operations
duplicate_columns: [id]   # optional: limit duplicate detection
fill_missing:             # required when fill_missing is an operation
  city: unknown
normalize:
  strip_strings: true
  collapse_whitespace: true
  null_tokens: ["", "null", "none", "na", "n/a"]
  lowercase_columns: [city]
```

Available operations, applied in order:

| Operation | Effect |
| --------- | ------ |
| `normalize` | strip/collapse whitespace, map null tokens to `None`, optional lowercasing |
| `drop_missing` | drop records with a missing configured field |
| `drop_duplicates` | keep first occurrence; ImageFolder deduplicates by content hash |
| `drop_malformed` | drop records flagged during reading |
| `fill_missing` | replace missing values from the `fill_missing` mapping |

Quality reports contain before/after `DatasetStats` (record/file counts, size,
missing values and records, duplicates, malformed records, per-field missing
counts) plus the full issue list.

## CLI

```bash
export ETK_DATA_HUB=/path/to/hub   # or pass --hub to each command

etk data import <source> [--name NAME] [--format csv]
etk data list
etk data show <dataset_id>
etk data validate <source>          # read-only; exit 1 when invalid
etk data inspect <source>
etk data clean <dataset_id> --config cleaning.yaml
etk data clean <dataset_id> --config cleaning.yaml --validate-only
```

## Image inspection

Pillow is optional. When installed, images are fully verified and decoded for
dimensions and mode. Without Pillow, a built-in header parser identifies
PNG/GIF/BMP/JPEG/WEBP/TIFF and reads dimensions for PNG, GIF, and BMP; other
formats are identified by signature with unknown dimensions. Install
`pillow` for full verification.

## Limitations

- Original copies inside the hub are preserved by convention and exclusive
  file creation, not by filesystem read-only flags.
- ImageFolder cleaning rewrites image files into the processed version;
  it does not transcode images.
- No visual annotation platform is included (out of scope for this module).
- Archive support covers ZIP and tar variants only; no RAR/7z.
