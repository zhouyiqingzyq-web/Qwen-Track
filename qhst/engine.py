"""Compatibility imports for the v0.1 public API.

New code should import from qhst.config, qhst.training or qhst.evaluation.
"""

from .config import read_cfg
from .protocols import check_rows
from .training.trainer import build, seed_all, train
from .evaluation import OnlineTracker, metrics, evaluate

__all__ = ["read_cfg", "check_rows", "build", "seed_all", "train", "OnlineTracker", "metrics", "evaluate"]
