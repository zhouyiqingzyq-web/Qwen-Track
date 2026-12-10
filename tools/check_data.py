"""Audit HOT manifests, split overlap, native cubes, and visible boxes."""

import argparse
import json
from pathlib import Path

import numpy as np

from qhst.config import read_cfg
from qhst.protocols import check_rows, read_cube, read_manifest, split_fingerprint, validate_disjoint


def frame_indices(count, limit):
    if limit is None or limit >= count:
        return list(range(count))
    if limit < 1:
        raise ValueError("--max-frames must be positive")
    if limit == 1:
        return [0]
    return sorted(set(np.linspace(0, count - 1, limit, dtype=int).tolist()))


def audit_split(name, rows, cfg, max_frames=None):
    check_rows(rows, cfg)
    domains = {}
    sequences = []
    for row in rows:
        frames = row["frames"]
        visible = row["visible"]
        if name != "train" and not visible[0]:
            raise ValueError(f"{name}/{row['name']}: initial frame requires valid GT")
        if not visible.any():
            raise ValueError(f"{name}/{row['name']}: no valid GT frames")
        selected = frame_indices(len(frames), max_frames)
        reference_shape = None
        for index in selected:
            try:
                cube = read_cube(frames[index], row)
            except Exception as exc:
                raise ValueError(f"{name}/{row['name']} frame {index} ({frames[index]}): {exc}") from exc
            shape = tuple(cube.shape)
            if reference_shape is not None and shape != reference_shape:
                raise ValueError(f"{name}/{row['name']}: variable cube shape {reference_shape} vs {shape} at frame {index}")
            reference_shape = shape
        height, width, channels = reference_shape
        expected_channels = row["bands"] + (3 if row["layout"].endswith("_RGB_HSI") or "rgb_frames" in row else 0)
        if channels != expected_channels:
            raise ValueError(f"{name}/{row['name']}: expected {expected_channels} decoded channels, got {channels}")
        boxes = row["boxes"]
        centers = boxes[:, :2] + boxes[:, 2:] / 2
        outside = visible & ((centers < 0).any(axis=1) | (centers[:, 0] >= width)
                             | (centers[:, 1] >= height))
        if outside.any():
            index = int(np.flatnonzero(outside)[0])
            raise ValueError(f"{name}/{row['name']} frame {index + 1} ({frames[index]}): "
                             f"visible GT {boxes[index].tolist()} center outside native cube "
                             f"{width}x{height}; verify coordinate scale or source annotation")
        domains[row["domain"]] = domains.get(row["domain"], 0) + 1
        sequences.append({"name": row["name"], "domain": row["domain"], "frames": len(frames),
                          "visible_frames": int(visible.sum()), "decoded_frames": len(selected),
                          "shape_hwc": list(reference_shape)})
    return {"sequences": len(rows), "frames": sum(len(row["frames"]) for row in rows),
            "decoded_frames": sum(item["decoded_frames"] for item in sequences),
            "visible_frames": sum(item["visible_frames"] for item in sequences),
            "domains": domains, "manifest_sha256": split_fingerprint(rows), "sequence_details": sequences}


def check_declared_visibility(path, rows):
    """Catch explicit visible=True boxes that read_manifest would mask as invalid."""
    raw_rows = json.loads(Path(path).read_text())
    for raw, row in zip(raw_rows, rows):
        declared = raw.get("visible")
        if declared is None:
            continue
        invalid = np.asarray(declared, dtype=bool) & ~row["visible"]
        if invalid.any():
            raise ValueError(f"{row['name']}: visible=True has invalid GT at frame {int(np.flatnonzero(invalid)[0])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", help=f"{split} manifest JSON")
    parser.add_argument("--max-frames", type=int, help="Decode at most N evenly spaced frames per sequence, including endpoints")
    parser.add_argument("--report", help="Write JSON audit report")
    args = parser.parse_args(argv)
    paths = {split: getattr(args, split) for split in ("train", "val", "test") if getattr(args, split)}
    if not paths:
        parser.error("provide at least one of --train, --val, --test")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    cfg = read_cfg(args.config)
    splits = {name: read_manifest(path) for name, path in paths.items()}
    for split, rows in splits.items():
        required = cfg["data"].get("required_train_split" if split == "train" else "required_test_split")
        if required is not None and any(row.get("source_split") != required for row in rows):
            raise ValueError(f"{split} manifest must contain only source_split={required}")
    for name, rows in splits.items():
        check_declared_visibility(paths[name], rows)
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            try:
                validate_disjoint(splits[first], splits[second])
            except ValueError as exc:
                raise ValueError(f"{first}/{second} split overlap: {exc}") from exc
    report = {name: audit_split(name, rows, cfg, args.max_frames) for name, rows in splits.items()}
    for name, result in report.items():
        print(f"{name}: {result['sequences']} sequences, {result['frames']} frames, "
              f"{result['decoded_frames']} decoded; SHA256 {result['manifest_sha256']}")
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    main()
