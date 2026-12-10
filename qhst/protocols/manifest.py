"""Explicit sequence manifests and reproducible split checks."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np


def read_manifest(path):
    source = Path(path).resolve()
    rows = json.loads(source.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty manifest: {source}")
    seen = set()
    for row in rows:
        for key in ("name", "domain", "frames", "boxes", "layout", "divisor", "bands", "rgb_indices"):
            if key not in row:
                raise ValueError(f"{source}: missing {key}")
        name = row["name"]
        if not isinstance(name, str) or name in seen or name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("Unsafe or duplicate sequence name")
        seen.add(name)
        if "source_split" in row and row["source_split"] not in ("train", "test"):
            raise ValueError(f"Invalid source_split in {name}")
        if not isinstance(row["frames"], list):
            raise ValueError(f"{name}: frames must be a list")
        row["frames"] = [str((source.parent / frame).resolve()) for frame in row["frames"]]
        if not row["frames"] or not all(Path(frame).is_file() for frame in row["frames"]):
            raise FileNotFoundError(f"Missing frame in {name}")
        if len(set(row["frames"])) != len(row["frames"]):
            raise ValueError(f"Repeated frame path in {name}")
        if "rgb_frames" in row:
            if row["layout"] in ("HWC_RGB_HSI", "CHW_RGB_HSI"):
                raise ValueError(f"{name}: RGB is already packed in each HSI frame")
            rgb_frames = row["rgb_frames"]
            if not isinstance(rgb_frames, list) or len(rgb_frames) != len(row["frames"]):
                raise ValueError(f"{name}: rgb_frames must match HSI frame count")
            row["rgb_frames"] = [str((source.parent / frame).resolve()) for frame in rgb_frames]
            if not all(Path(frame).is_file() for frame in row["rgb_frames"]):
                raise FileNotFoundError(f"Missing RGB frame in {name}")
            if len(set(row["rgb_frames"])) != len(row["rgb_frames"]):
                raise ValueError(f"Repeated RGB frame path in {name}")
            rgb_divisor = row.get("rgb_divisor", 255)
            if (not isinstance(rgb_divisor, (int, float)) or isinstance(rgb_divisor, bool)
                    or not np.isfinite(rgb_divisor) or rgb_divisor <= 0):
                raise ValueError(f"Invalid rgb_divisor in {name}")
            row["rgb_divisor"] = rgb_divisor
            row["_rgb_by_frame"] = dict(zip(row["frames"], row["rgb_frames"]))
        row["boxes"] = np.asarray(row["boxes"], dtype=np.float32)
        if row["boxes"].shape != (len(row["frames"]), 4):
            raise ValueError(f"Frame/box count mismatch in {name}")
        if not isinstance(row["bands"], int) or isinstance(row["bands"], bool) or row["bands"] < 3:
            raise ValueError(f"Invalid band count in {name}")
        if not isinstance(row["divisor"], (int, float)) or not np.isfinite(row["divisor"]) or row["divisor"] <= 0:
            raise ValueError(f"Invalid divisor in {name}")
        normalization = row.get("normalization", "divisor")
        if normalization not in ("divisor", "frame_band_minmax_uint8"):
            raise ValueError(f"Unknown normalization in {name}: {normalization}")
        row["normalization"] = normalization
        if row["layout"] not in ("HWC", "CHW", "HWC_RGB_HSI", "CHW_RGB_HSI", "mosaic"):
            raise ValueError(f"Unknown layout in {name}: {row['layout']}")
        if row["layout"] == "mosaic":
            size, order = row.get("mosaic_size"), row.get("mosaic_order")
            if (not isinstance(size, int) or size < 1 or not isinstance(order, list)
                    or len(order) != row["bands"] or any(not isinstance(i, int) for i in order)
                    or len(set(order)) != len(order) or any(i < 0 or i >= size * size for i in order)):
                raise ValueError(f"Invalid mosaic geometry/order in {name}")
        indices = row["rgb_indices"]
        if (not isinstance(indices, list) or len(indices) != 3
                or any(not isinstance(i, int) or isinstance(i, bool) for i in indices)
                or min(indices) < 0 or max(indices) >= row["bands"]):
            raise ValueError(f"Invalid pseudo RGB band indices in {name}")
        raw_visible = row.get("visible", [True] * len(row["frames"]))
        if not isinstance(raw_visible, list) or any(not isinstance(value, bool) for value in raw_visible):
            raise ValueError(f"Visibility must be a boolean list in {name}")
        row["visible"] = np.asarray(raw_visible, dtype=bool)
        if row["visible"].shape != (len(row["frames"]),):
            raise ValueError(f"Visibility length mismatch in {name}")
        row["visible"] &= np.isfinite(row["boxes"]).all(1) & (row["boxes"][:, 2:] > 0).all(1)
    return rows


def check_rows(rows, cfg):
    for row in rows:
        if cfg["model"]["domains"].get(row["domain"]) != row["bands"]:
            raise ValueError(f"Domain mismatch: {row['name']}")


def validate_disjoint(train_rows, test_rows):
    train_names = {row["name"] for row in train_rows}
    test_names = {row["name"] for row in test_rows}
    if train_names & test_names:
        raise ValueError(f"Sequence names overlap: {sorted(train_names & test_names)[:5]}")
    train_paths = {frame for row in train_rows for frame in row["frames"] + row.get("rgb_frames", [])}
    test_paths = {frame for row in test_rows for frame in row["frames"] + row.get("rgb_frames", [])}
    if train_paths & test_paths:
        raise ValueError("Train/test frame path overlap")


def split_fingerprint(rows):
    """Hash manifest meaning; copied image content requires a separate audit."""
    canonical = []
    for row in sorted(rows, key=lambda item: item["name"]):
        canonical.append({
            "name": row["name"], "source_sequence": row.get("source_sequence"),
            "source_split": row.get("source_split"),
            "domain": row["domain"], "bands": row["bands"],
            "layout": row["layout"], "divisor": row["divisor"],
            "normalization": row.get("normalization", "divisor"),
            "rgb_indices": row["rgb_indices"], "frames": row["frames"],
            "rgb_frames": row.get("rgb_frames"), "rgb_divisor": row.get("rgb_divisor"),
            "boxes": [[float(value) if np.isfinite(value) else None for value in box]
                      for box in row["boxes"]],
            "visible": row["visible"].tolist(),
            "mat_key": row.get("mat_key"), "mosaic_size": row.get("mosaic_size"),
            "mosaic_order": row.get("mosaic_order"), "gt_transform": row.get("gt_transform"),
        })
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()
