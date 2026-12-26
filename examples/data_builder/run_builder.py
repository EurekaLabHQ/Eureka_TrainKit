"""Reproducible, stratified dataset building without ML dependencies.

Run from the repository root:

    python examples/data_builder/run_builder.py
"""

from trainkit.data import DatasetBuilder


def main() -> None:
    records = [{"id": index, "feature": index / 10, "label": index % 2} for index in range(40)]
    builder = DatasetBuilder(
        ratios={"train": 0.5, "validation": 0.25, "test": 0.25},
        random_state=42,
    )
    result = builder.split(records, stratify=True)

    print("Partition counts:", result.version.counts)
    print("Version:", result.version.version_id)
    print("Split checksum:", result.version.split_checksum)
    print("Integrity valid:", result.integrity.valid)
    print("Leakage valid:", result.leakage.valid)
    for name, partition in (
        ("train", result.train),
        ("validation", result.validation),
        ("test", result.test),
    ):
        labels = {label: sum(row["label"] == label for row in partition) for label in (0, 1)}
        print(f"  {name}: {len(partition)} records, labels={labels}")


if __name__ == "__main__":
    main()
