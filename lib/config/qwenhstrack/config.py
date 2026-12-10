"""Read and validate a QwenHSTrack experiment YAML file."""

from qhst.config import read_cfg


def load_config(path):
    return read_cfg(path)
