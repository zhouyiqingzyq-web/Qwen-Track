"""Arguments shared by the conventional tracking entry points."""

import argparse


def parse_args(mode, argv=None):
    parser = argparse.ArgumentParser(prog=f"tracking/{mode}.py")
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument("--manifest", required=True, help="Train or test sequence manifest")
    parser.add_argument("--out", required=True, help="Checkpoint or result directory")
    parser.add_argument("--checkpoint", required=mode == "test",
                        help="Resume checkpoint for train; model checkpoint for test")
    if mode == "train":
        parser.add_argument("--val-manifest", help="Independent validation split")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)
