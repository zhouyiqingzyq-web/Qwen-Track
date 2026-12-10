"""Build an explicit manifest for one HOT domain and one split."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def natural(path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def safe_name(domain, sequence):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", sequence)
    if cleaned != sequence:
        cleaned += "_" + hashlib.sha256(sequence.encode()).hexdigest()[:8]
    return f"{domain}_{cleaned}"


def load_boxes(path, delimiter):
    separator = {"comma": ",", "space": None, "tab": "\t", "auto": None}[delimiter]
    boxes = []
    lines = Path(path).read_text().splitlines()
    # np.loadtxt in the DaSSP IMEC25 test loader accepts trailing blank rows.
    # Keep internal blank rows invalid so frame/annotation alignment stays explicit.
    while lines and not lines[-1].strip():
        lines.pop()
    for index, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line:
            raise ValueError(f"{path}:{index}: empty GT row")
        if separator == "," and line.endswith(","):
            line = line[:-1]
        parts = re.split(r"[\s,]+", line) if delimiter == "auto" else (
            line.split(separator) if separator is not None else line.split())
        if len(parts) != 4:
            raise ValueError(f"{path}:{index}: expected four xywh values, got {len(parts)}")
        boxes.append([float(part.strip()) for part in parts])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="Domain/split root containing sequence directories")
    p.add_argument("--out", required=True)
    p.add_argument("--domain", required=True)
    p.add_argument("--source-split", choices=("train", "test"),
                   help="Explicit protocol role; HOT2023 validation directory is the official test split")
    p.add_argument("--name-prefix", default="", help="Explicit split label before sequence name, e.g. train_ or val_")
    p.add_argument("--bands", type=int, required=True)
    p.add_argument("--layout", choices=("CHW", "HWC", "CHW_RGB_HSI", "HWC_RGB_HSI", "mosaic"), required=True)
    p.add_argument("--divisor", type=float, required=True)
    p.add_argument("--normalization", choices=("divisor", "frame_band_minmax_uint8"), default="divisor")
    p.add_argument("--rgb-indices", nargs=3, type=int, required=True)
    p.add_argument("--frames", required=True, help="Glob relative to each HSI sequence, e.g. *.png")
    p.add_argument("--rgb-root", help="Optional aligned false-color domain/split root")
    p.add_argument("--rgb-frames", help="Glob relative to each RGB sequence, e.g. *.jpg")
    p.add_argument("--rgb-divisor", type=float, default=255.)
    p.add_argument("--gt", required=True)
    p.add_argument("--visible", help="Optional one-column 0/1 file relative to each HSI sequence")
    p.add_argument("--delimiter", choices=("comma", "space", "tab", "auto"), default="comma")
    p.add_argument("--one-based", action="store_true")
    p.add_argument("--box-scale", type=float, default=1., help="Explicit GT coordinate scale")
    p.add_argument("--floor-box-after-scale", action="store_true",
                   help="Apply floor to each xywh value after scale (DaSSP IMEC25 uses floor(raw/5))")
    p.add_argument("--truncate-unlabelled-tail", action="store_true",
                   help="DaSSP IMEC25 training only: drop trailing unlabelled frames from a contiguous 0001 prefix")
    p.add_argument("--mat-key")
    p.add_argument("--mosaic-size", type=int)
    p.add_argument("--mosaic-order", nargs="+", type=int)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if bool(a.rgb_root) != bool(a.rgb_frames):
        raise ValueError("Provide --rgb-root and --rgb-frames together")
    if a.rgb_root and a.layout.endswith("_RGB_HSI"):
        raise ValueError("Packed RGB+HSI layout cannot also use separate RGB frames")
    if not np.isfinite(a.box_scale) or a.box_scale <= 0:
        raise ValueError("--box-scale must be positive and finite")
    if not re.fullmatch(r"[A-Za-z0-9_.-]*", a.name_prefix):
        raise ValueError("--name-prefix must contain only safe filename characters")
    root = Path(a.root).resolve()
    rgb_root = Path(a.rgb_root).resolve() if a.rgb_root else None
    rows = []
    for sequence in sorted(root.iterdir()):
        if not sequence.is_dir():
            continue
        full_frames = sorted(sequence.glob(a.frames), key=natural)
        if not full_frames:
            raise ValueError(f"No matching HSI frames in {sequence}")
        if a.truncate_unlabelled_tail and [path.stem for path in full_frames] != [
                f"{index:04d}" for index in range(1, len(full_frames) + 1)]:
            raise ValueError(f"{sequence}: expected contiguous 0001 frame IDs")
        boxes = load_boxes(sequence / a.gt, a.delimiter)
        if boxes.shape != (len(full_frames), 4):
            if not (a.truncate_unlabelled_tail and 5 <= len(boxes) < len(full_frames)):
                raise ValueError(f"{sequence}: GT must be aligned xywh, got {boxes.shape} for {len(full_frames)} frames")
        frames = full_frames[:len(boxes)]
        if a.one_based:
            boxes[:, :2] -= 1
        boxes *= a.box_scale
        if a.floor_box_after_scale:
            boxes = np.floor(boxes)
        row = {"name": safe_name(a.domain, a.name_prefix + sequence.name),
               "source_sequence": sequence.name, "domain": a.domain,
               "bands": a.bands, "layout": a.layout, "divisor": a.divisor,
               "normalization": a.normalization, "rgb_indices": a.rgb_indices,
               "frames": [str(frame) for frame in frames], "boxes": boxes.tolist(),
               "gt_transform": {"one_based": a.one_based, "scale": a.box_scale,
                                "delimiter": a.delimiter,
                                "floor_after_scale": a.floor_box_after_scale,
                                "truncated_unlabelled_tail": len(frames) != len(full_frames)}}
        if a.source_split is not None:
            row["source_split"] = a.source_split
        if rgb_root is not None:
            rgb_sequence = rgb_root / sequence.name
            rgb_frames = sorted(rgb_sequence.glob(a.rgb_frames), key=natural)
            if len(rgb_frames) != len(full_frames) or any(h.stem != r.stem for h, r in zip(full_frames, rgb_frames)):
                raise ValueError(f"{sequence}: HSI and RGB frames must have matching stems and counts")
            rgb_frames = rgb_frames[:len(frames)]
            row["rgb_frames"] = [str(frame) for frame in rgb_frames]
            row["rgb_divisor"] = a.rgb_divisor
        if a.visible:
            visible = np.loadtxt(sequence / a.visible, ndmin=1)
            if visible.shape != (len(frames),) or not np.isfinite(visible).all() or not np.isin(visible, [0, 1]).all():
                raise ValueError(f"{sequence}: visibility must contain exactly one 0/1 value per frame")
            row["visible"] = visible.astype(bool).tolist()
        if a.mat_key:
            row["mat_key"] = a.mat_key
        if a.layout == "mosaic":
            if not a.mosaic_size or a.mosaic_order is None or len(a.mosaic_order) != a.bands:
                raise ValueError("Provide exact mosaic geometry and band order")
            row.update(mosaic_size=a.mosaic_size, mosaic_order=a.mosaic_order)
        rows.append(row)
    if not rows:
        raise ValueError("No sequences found")
    destination = Path(a.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rows, indent=2))
    print(f"{len(rows)} sequences -> {destination}")


if __name__ == "__main__":
    main()
