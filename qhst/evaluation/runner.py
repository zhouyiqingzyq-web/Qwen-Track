"""Sequence-level evaluation, result export and checkpoint loading."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from qhst.protocols import check_rows, read_cube, read_manifest, split_fingerprint
from .metrics import PROTOCOL, metrics
from .online import OnlineTracker


def evaluate_model(net, cfg, rows, device, out=None):
    check_rows(rows, cfg)
    output_dir = Path(out) if out is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    was_training = net.training
    tracker = OnlineTracker(net, cfg, device)
    results = []
    try:
        for row in rows:
            if not row["visible"][0]:
                raise ValueError(f"Initial frame requires valid box: {row['name']}")
            boxes = [tracker.initialize(read_cube(row["frames"][0], row), row["boxes"][0], row)]
            elapsed = 0.
            for frame in row["frames"][1:]:
                image = read_cube(frame, row)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                boxes.append(tracker.track(image))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed += time.perf_counter() - start
            boxes = np.stack(boxes)
            if output_dir is not None:
                np.savetxt(output_dir / (row["name"] + ".txt"), boxes, fmt="%.6f", delimiter=",")
            visible = row["visible"].copy()
            if not cfg.get("test", {}).get("include_initial", True):
                visible[0] = False
            scores = metrics(boxes, row["boxes"], visible)
            results.append({"name": row["name"], "domain": row["domain"],
                            "fps": (len(boxes) - 1) / max(elapsed, 1e-9), **scores})
    finally:
        net.train(was_training)

    def average(items):
        result = {key: float(np.mean([item[key] for item in items])) for key in ("auc", "dp20", "fps")}
        for key in ("success", "precision"):
            result[key] = np.mean([item[key] for item in items], axis=0).tolist()
        return result

    summary = {
        "overall": average(results),
        "domains": {domain: average([item for item in results if item["domain"] == domain])
                    for domain in sorted({item["domain"] for item in results})},
        "sequences": results,
        "manifest_sha256": split_fingerprint(rows),
        "protocol": f"{PROTOCOL}; FPS crop+model+decode, excludes image IO/initialization",
    }
    if output_dir is not None:
        (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def evaluate(cfg, manifest, checkpoint, out, device):
    from qhst.training.trainer import build

    rows = read_manifest(manifest)
    check_rows(rows, cfg)
    required_split = cfg["data"].get("required_test_split")
    if required_split is not None and any(row.get("source_split") != required_split for row in rows):
        raise ValueError(f"Test manifest must contain only source_split={required_split}")
    net = build(cfg, device)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["config"]["model"] != cfg["model"] or saved["config"]["data"] != cfg["data"]:
        raise ValueError("Checkpoint architecture/data config mismatch")
    net.load_state_dict(saved["model"], strict=True)
    summary = evaluate_model(net, cfg, rows, device, out)
    print(json.dumps(summary["overall"]))
    return summary
