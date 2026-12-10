"""Compare HOT2023 decoded pixels with the DaSSP hsi3d.X2Cube formula."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from qhst.protocols.spectral import read_cube


def compare(raw_path, rgb_path, domain):
    size = 5 if domain in ("NIR", "IMEC25") else 4
    bands = 15 if domain == "RedNIR" else size * size
    raw = cv2.imread(str(raw_path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if raw is None or raw.ndim != 2 or rgb is None:
        raise ValueError(f"Missing or invalid DaSSP frame pair: {raw_path}, {rgb_path}")
    if raw.shape[0] % size or raw.shape[1] % size:
        raise ValueError(f"Mosaic shape {raw.shape} is not divisible by {size}")
    # Same arithmetic as DaSSP lib/train/dataset/hsi3d.py:X2Cube.
    cube = np.stack([raw[i // size::size, i % size::size] for i in range(size * size)], axis=-1)
    low = cube.min(axis=(0, 1), keepdims=True)
    high = cube.max(axis=(0, 1), keepdims=True)
    hsi = ((cube - low) / (high - low + 1e-6) * 255).astype(np.uint8)[..., :bands]
    reference = np.concatenate((cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), hsi), axis=-1).astype(np.float32) / 255
    row = dict(layout="mosaic", mosaic_size=size, mosaic_order=list(range(bands)), bands=bands,
               divisor=255, normalization="frame_band_minmax_uint8",
               frames=[str(raw_path.resolve())], rgb_frames=[str(rgb_path.resolve())])
    actual = read_cube(raw_path, row)
    if actual.shape != reference.shape:
        raise AssertionError(f"Shape mismatch: {actual.shape} vs {reference.shape}")
    difference = np.abs(actual - reference)
    print(f"{domain}: {raw_path} shape={actual.shape} max_abs={difference.max()} mismatched={np.count_nonzero(difference)}")
    if np.any(difference):
        raise AssertionError(f"Pixel mismatch: {domain} {raw_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="HOT2023 training or testing directory")
    parser.add_argument("--domains", nargs="+", choices=("VIS", "RedNIR", "NIR"), default=("VIS", "RedNIR", "NIR"))
    parser.add_argument("--frames-per-domain", type=int, default=1)
    parser.add_argument("--raw", type=Path, help="Explicit mosaic PNG/TIF; pair with --rgb")
    parser.add_argument("--rgb", type=Path, help="Explicit aligned false-color JPG")
    parser.add_argument("--domain", choices=("VIS", "RedNIR", "NIR", "IMEC25"), help="Domain of explicit pair")
    args = parser.parse_args()
    if args.raw or args.rgb or args.domain:
        if not (args.raw and args.rgb and args.domain) or args.root:
            parser.error("Use --raw, --rgb and --domain together, without --root")
        compare(args.raw, args.rgb, args.domain)
        return
    if args.root is None:
        parser.error("Provide --root or an explicit --raw/--rgb/--domain pair")
    if args.frames_per_domain < 1:
        parser.error("--frames-per-domain must be positive")
    for domain in args.domains:
        raw_dir = args.root / f"HSI-{domain}"
        rgb_dir = args.root / f"HSI-{domain}-FalseColor"
        frames = sorted(raw_dir.glob("*/*.png"))[:args.frames_per_domain]
        if len(frames) < args.frames_per_domain:
            raise FileNotFoundError(f"Not enough raw frames under {raw_dir}")
        for raw_path in frames:
            rgb_path = rgb_dir / raw_path.parent.name / (raw_path.stem + ".jpg")
            compare(raw_path, rgb_path, domain)


if __name__ == "__main__":
    main()
