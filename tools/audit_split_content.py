"""Find exact train/test image duplicates without hashing files of unique sizes."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from qhst.protocols import read_manifest, validate_disjoint


def files_by_kind(rows):
    for row in rows:
        for path in row["frames"]:
            yield "hsi", path
        for path in row.get("rgb_frames", []):
            yield "false_color", path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(train_rows, test_rows):
    validate_disjoint(train_rows, test_rows)
    train_sizes = defaultdict(list)
    train_files = list(files_by_kind(train_rows))
    test_files = list(files_by_kind(test_rows))
    for kind, path in train_files:
        train_sizes[(kind, Path(path).stat().st_size)].append(path)
    candidates = defaultdict(list)
    for kind, path in test_files:
        key = (kind, Path(path).stat().st_size)
        if key in train_sizes:
            candidates[key].append(path)
    duplicates = []
    hashed_train = hashed_test = 0
    for key, test_paths in candidates.items():
        train_digests = defaultdict(list)
        for path in train_sizes[key]:
            train_digests[sha256(path)].append(path)
            hashed_train += 1
        for path in test_paths:
            digest = sha256(path)
            hashed_test += 1
            for train_path in train_digests.get(digest, []):
                duplicates.append({"kind": key[0], "sha256": digest,
                                   "train": train_path, "test": path})
    return {"train_files": len(train_files), "test_files": len(test_files),
            "hashed_train_candidates": hashed_train,
            "hashed_test_candidates": hashed_test,
            "exact_duplicates": duplicates}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    result = audit(read_manifest(args.train), read_manifest(args.test))
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"train={result['train_files']} test={result['test_files']} "
          f"hashed={result['hashed_train_candidates']}+{result['hashed_test_candidates']} "
          f"exact_duplicates={len(result['exact_duplicates'])}")
    if result["exact_duplicates"]:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    main()
