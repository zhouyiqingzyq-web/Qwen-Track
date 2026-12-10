"""Generate small, deterministic three-domain tracking data for smoke tests."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "demo")
    parser.add_argument("--force", action="store_true", help="Replace existing generated demo files")
    args = parser.parse_args(argv)
    root = args.out.resolve()
    targets = [root / f"{domain}_{split}" / f"{index:04d}.npy"
               for domain in ("VIS", "NIR", "RedNIR") for split in ("train", "test")
               for index in range(10)] + [root / "train.json", root / "test.json"]
    present = [path for path in targets if path.exists()]
    if present and not args.force:
        raise FileExistsError(f"Demo files already exist in {root}; use --force to regenerate")
    rows = []
    rng = np.random.default_rng(42)
    for domain, bands in (("VIS", 16), ("NIR", 25), ("RedNIR", 15)):
        for split in ("train", "test"):
            name = f"{domain}_{split}"
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            files, boxes = [], []
            for index in range(10):
                x, y = 10 + index, 15 + index // 2
                cube = rng.random((64, 80, bands), dtype=np.float32) * .15
                cube[y:y + 12, x:x + 12, :] = np.linspace(.35, .95, bands)[None, None, :]
                frame = folder / f"{index:04d}.npy"
                np.save(frame, cube)
                files.append(str(frame.relative_to(root)))
                boxes.append([x, y, 12, 12])
            rows.append({"name": name, "domain": domain, "frames": files, "boxes": boxes,
                         "layout": "HWC", "divisor": 1, "bands": bands,
                         "rgb_indices": [0, bands // 2, bands - 1]})
    for split in ("train", "test"):
        (root / f"{split}.json").write_text(json.dumps(
            [row for row in rows if row["name"].endswith("_" + split)], indent=2) + "\n")
    print(f"Generated 60 frames and two manifests in {root}")


if __name__ == "__main__":
    main()
