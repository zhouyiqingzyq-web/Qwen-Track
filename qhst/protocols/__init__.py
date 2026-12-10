"""Dataset metadata, spectral decoding, geometry and split audits."""

from .manifest import read_manifest, check_rows, split_fingerprint, validate_disjoint
from .spectral import read_cube
from .geometry import crop, map_back, clip_box

__all__ = ["read_manifest", "check_rows", "split_fingerprint", "validate_disjoint", "read_cube", "crop", "map_back", "clip_box"]
