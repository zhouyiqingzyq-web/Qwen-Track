"""Audit exported online boxes against the official HOT2023 test manifest."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from qhst.protocols import read_manifest, split_fingerprint


def verify(manifest, results, expected_split="test"):
    rows = read_manifest(manifest)
    if any(row.get("source_split") != expected_split for row in rows):
        raise ValueError(f"Prediction manifest must contain only source_split={expected_split}")
    directory = Path(results)
    summary = json.loads((directory / "metrics.json").read_text())
    if summary["manifest_sha256"] != split_fingerprint(rows):
        raise ValueError("Prediction summary uses another test manifest")
    if "qhst_ope_v1" not in summary["protocol"]:
        raise ValueError("Prediction summary lacks the internal protocol identifier")
    expected = {row["name"] for row in rows}
    actual = {path.stem for path in directory.glob("*.txt")}
    if actual != expected:
        raise ValueError(f"Prediction files missing={sorted(expected - actual)[:8]}, extra={sorted(actual - expected)[:8]}")
    if {item["name"] for item in summary["sequences"]} != expected:
        raise ValueError("Per-sequence metrics do not match prediction files")
    domains = Counter()
    frame_count = 0
    for row in rows:
        boxes = np.loadtxt(directory / (row["name"] + ".txt"), delimiter=",").reshape(-1, 4)
        if boxes.shape != (len(row["frames"]), 4):
            raise ValueError(f"Wrong box count for {row['name']}: {boxes.shape}")
        if not np.isfinite(boxes).all() or (boxes[:, 2:] <= 0).any():
            raise ValueError(f"Nonfinite or nonpositive box in {row['name']}")
        np.testing.assert_allclose(boxes[0], row["boxes"][0], atol=1e-6, rtol=0,
                                   err_msg=f"First-frame initialization differs for {row['name']}")
        domains[row["domain"]] += 1
        frame_count += len(row["frames"])
    if set(summary["domains"]) != set(domains):
        raise ValueError("Domain metrics are incomplete")
    return {"sequences": len(rows), "frames": frame_count, "domains": dict(domains),
            "protocol": summary["protocol"], "initial_boxes_match": True,
            "boxes_finite_and_positive": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    outcome = verify(args.manifest, args.results)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(outcome, indent=2) + "\n")
    print(json.dumps(outcome, indent=2))
