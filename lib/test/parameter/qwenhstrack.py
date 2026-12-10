"""Test parameters from the validated training experiment YAML."""

from lib.config.qwenhstrack import load_config


def parameters(config_path):
    return load_config(config_path)


__all__ = ["parameters"]
