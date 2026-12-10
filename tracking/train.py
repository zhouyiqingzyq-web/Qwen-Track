"""Train QwenHSTrack from a validated YAML and sequence manifest."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.qwenhstrack import load_config
from lib.train.trainers import train
from tracking._args import parse_args


def main(argv=None):
    args = parse_args("train", argv)
    cfg = load_config(args.config)
    return train(cfg, args.manifest, args.out, torch.device(args.device),
                 resume=args.checkpoint, val_manifest=args.val_manifest)


if __name__ == "__main__":
    main()
