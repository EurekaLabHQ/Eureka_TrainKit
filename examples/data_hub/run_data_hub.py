"""DataHub and DataCleaner walkthrough using the bundled sample data.

Run from the repository root (or any directory):

    python examples/data_hub/run_data_hub.py

The script imports the sample CSV into a local hub under
``examples/data_hub/.example-workspace/``, inspects it, projects a cleaning
run, then writes a processed version. Original files are never modified.
"""

from pathlib import Path

from trainkit.data import DataCleaner, DataHub

EXAMPLE_DIR = Path(__file__).resolve().parent
HUB_ROOT = EXAMPLE_DIR / ".example-workspace" / "data_hub"


def main() -> None:
    hub = DataHub(HUB_ROOT)
    cleaner = DataCleaner(hub)

    source = EXAMPLE_DIR / "data" / "people.csv"
    print(f"Importing {source}")
    dataset = hub.import_dataset(source, name="people-sample")
    print(f"  dataset_id: {dataset.dataset_id}")
    print(f"  records:    {dataset.record_count}")
    print(f"  fields:     {dataset.fields}")
    print(f"  root:       {dataset.root}")

    info = hub.inspect_source(source)
    print("\nInspection (read-only, no import needed):")
    print(f"  field types: {info.field_types}")
    print(f"  preview:     {info.preview[:2]}")

    config = EXAMPLE_DIR / "cleaning" / "standard.yaml"
    projected = cleaner.validate_dataset(dataset.dataset_id, config)
    print("\nProjected cleaning (validation only, nothing written):")
    print(f"  records:          {projected.before.records} -> {projected.after.records}")
    print(
        f"  missing values:   {projected.before.missing_values} -> {projected.after.missing_values}"
    )
    print(
        f"  duplicate rows:   {projected.before.duplicate_records} -> {projected.after.duplicate_records}"
    )

    result = cleaner.clean_dataset(dataset.dataset_id, config)
    version = result.version
    assert version is not None
    print("\nCleaned dataset written as a new processed version:")
    print(f"  version_id: {version.version_id}")
    print(f"  root:       {version.root}")
    print(f"  records:    {version.record_count}")
    print(f"  config:     {version.root}/cleaning_config.json")
    print(f"  report:     {version.root}/quality_report.json")

    original = hub.read_dataset(dataset.dataset_id)
    print(f"\nOriginal dataset untouched: {len(original.records)} records still stored")


if __name__ == "__main__":
    main()
