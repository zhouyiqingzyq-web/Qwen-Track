"""Prepare a candidate train manifest excluding entire sequences with exact test-frame overlap."""

import argparse
import json
from pathlib import Path

from qhst.protocols import read_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--overlap-report", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    raw = json.loads(Path(args.train).read_text())
    train_rows = read_manifest(args.train)
    test_rows = read_manifest(args.test)
    report = json.loads(Path(args.overlap_report).read_text())
    duplicates = report.get("exact_duplicates")
    if not duplicates:
        raise ValueError("Overlap report has no exact duplicates; no exclusion needed")
    train_paths = {path for row in train_rows for path in row["frames"] + row.get("rgb_frames", [])}
    test_paths = {path for row in test_rows for path in row["frames"] + row.get("rgb_frames", [])}
    if any(item["train"] not in train_paths or item["test"] not in test_paths for item in duplicates):
        raise ValueError("Overlap report does not match the supplied train/test manifests")
    bad_paths = {item["train"] for item in duplicates}
    excluded = [row["name"] for row in train_rows
                if bad_paths.intersection(row["frames"] + row.get("rgb_frames", []))]
    if not excluded:
        raise ValueError("No matching training sequence found")
    filtered = [row for row in train_rows if row["name"] not in excluded]
    result = [raw_row for raw_row, row in zip(raw, train_rows) if row["name"] not in excluded]
    if not result:
        raise ValueError("Exclusion would leave an empty training manifest")
    if bad_paths.intersection(path for row in filtered for path in row["frames"] + row.get("rgb_frames", [])):
        raise AssertionError("An exact overlap remained in the candidate manifest")
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Excluded {len(excluded)} training sequences: {', '.join(excluded)}; "
          f"remaining {len(result)} sequences, {sum(len(row['frames']) for row in result)} frames")


if __name__ == "__main__":
    main()
