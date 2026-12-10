"""Installed command-line entry point for training and sequence evaluation."""

import argparse

import torch

from .config import read_cfg
from .evaluation import evaluate
from .training import train


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qhst")
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--val-manifest", help="Validation split for selecting best.pt during training")
    parser.add_argument("--stop-after-epoch", type=int,
                        help="Stop after saving this epoch, preserving the full config for exact resume")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    cfg = read_cfg(args.config)
    device = torch.device(args.device)
    if args.mode == "train":
        train(cfg, args.manifest, args.out, device, args.checkpoint, args.val_manifest,
              args.stop_after_epoch)
    else:
        if not args.checkpoint:
            parser.error("test requires --checkpoint")
        if args.val_manifest:
            parser.error("--val-manifest is only valid for train")
        if args.stop_after_epoch is not None:
            parser.error("--stop-after-epoch is only valid for train")
        evaluate(cfg, args.manifest, args.checkpoint, args.out, device)


if __name__ == "__main__":
    main()
