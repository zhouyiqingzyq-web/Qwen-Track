"""Evaluate a trained QwenHSTrack checkpoint on a sequence manifest."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.test.evaluation import evaluate
from lib.test.parameter import parameters
from tracking._args import parse_args


def main(argv=None):
    args = parse_args("test", argv)
    cfg = parameters(args.config)
    return evaluate(cfg, args.manifest, args.checkpoint, args.out, torch.device(args.device))


if __name__ == "__main__":
    main()
