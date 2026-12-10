"""Render representative decoded false-color frames and GT boxes from a manifest."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from qhst.protocols import read_cube, read_manifest
from tools.check_data import frame_indices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequence", action="append", help="Sequence name; repeat to select several")
    parser.add_argument("--max-sequences", type=int, default=3)
    parser.add_argument("--frames-per-sequence", type=int, default=3)
    args = parser.parse_args(argv)
    if args.max_sequences < 1 or args.frames_per_sequence < 1:
        parser.error("sequence and frame limits must be positive")
    rows = read_manifest(args.manifest)
    if args.sequence:
        selected = [row for row in rows if row["name"] in set(args.sequence)]
        missing = set(args.sequence) - {row["name"] for row in selected}
        if missing:
            parser.error(f"Unknown sequences: {sorted(missing)}")
    else:
        selected = rows[:args.max_sequences]
    args.out.mkdir(parents=True, exist_ok=True)
    created = []
    for row in selected:
        folder = args.out / row["name"]
        folder.mkdir(parents=True, exist_ok=True)
        for index in frame_indices(len(row["frames"]), args.frames_per_sequence):
            cube = read_cube(row["frames"][index], row)
            rgb = cube[..., :3] if row["layout"].endswith("_RGB_HSI") or "rgb_frames" in row else cube[..., row["rgb_indices"]]
            image = Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8), mode="RGB")
            draw = ImageDraw.Draw(image)
            if row["visible"][index]:
                x, y, width, height = [float(value) for value in row["boxes"][index]]
                draw.rectangle((x, y, x + width, y + height), outline=(255, 0, 0), width=2)
            path = folder / f"{index:06d}.png"
            image.save(path)
            created.append(str(path))
    print(f"Rendered {len(created)} frames in {args.out}")
    return created


if __name__ == "__main__":
    main()
