"""Combine disjoint domain manifests into one portable absolute-path manifest."""

import argparse
import json
from pathlib import Path

from qhst.config import read_cfg
from qhst.protocols import check_rows, read_manifest, validate_disjoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", help="Input manifest JSON files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", help="Optional experiment YAML for domain/band validation")
    parser.add_argument("--force", action="store_true", help="Replace an existing output manifest")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if any(Path(path).resolve() == output for path in args.manifests):
        parser.error("--out must differ from every input manifest")
    cfg = read_cfg(args.config) if args.config else None
    loaded = []
    combined = []
    for source in args.manifests:
        path = Path(source).resolve()
        rows = read_manifest(path)
        if cfg is not None:
            check_rows(rows, cfg)
        for prior in loaded:
            validate_disjoint(prior, rows)
        loaded.append(rows)
        raw_rows = json.loads(path.read_text())
        for row in raw_rows:
            row["frames"] = [str((path.parent / frame).resolve()) for frame in row["frames"]]
            if "rgb_frames" in row:
                row["rgb_frames"] = [str((path.parent / frame).resolve()) for frame in row["rgb_frames"]]
            combined.append(row)
    if len({row["name"] for row in combined}) != len(combined):
        raise ValueError("Duplicate sequence names in merged manifest")
    content = json.dumps(combined, indent=2) + "\n"
    if output.exists() and output.read_text() != content and not args.force:
        raise FileExistsError(f"Existing output differs: {output}; use --force to replace")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or output.read_text() != content:
        output.write_text(content)
    read_manifest(output)
    print(f"Merged {len(combined)} sequences from {len(args.manifests)} manifests into {output}")
    return output


if __name__ == "__main__":
    main()
