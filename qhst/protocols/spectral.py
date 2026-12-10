"""Decode native hyperspectral cubes without guessing sensor conventions."""

from pathlib import Path

import numpy as np
from PIL import Image


def read_cube(path, row):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        array = np.load(path, allow_pickle=False)
    elif ext == ".mat":
        from scipy.io import loadmat
        if "mat_key" not in row:
            raise ValueError("Specify mat_key explicitly")
        array = loadmat(path)[row["mat_key"]]
    elif ext in (".png", ".tif", ".tiff"):
        array = np.asarray(Image.open(path))
    else:
        raise ValueError(f"Unsupported format {ext}; convert to native .npy")
    layout = row["layout"]
    if layout in ("CHW", "CHW_RGB_HSI"):
        if array.ndim != 3:
            raise ValueError("Expected CHW cube")
        array = array.transpose(1, 2, 0)
    elif layout == "mosaic":
        if array.ndim != 2:
            raise ValueError("Expected single channel mosaic")
        size = int(row["mosaic_size"])
        order = row["mosaic_order"]
        if (size < 1 or array.shape[0] % size or array.shape[1] % size
                or len(order) != row["bands"] or len(set(order)) != len(order)
                or any(i < 0 or i >= size * size for i in order)):
            raise ValueError("Invalid mosaic geometry/order")
        array = np.stack([array[i // size::size, i % size::size] for i in order], axis=-1)
    elif layout not in ("HWC", "HWC_RGB_HSI"):
        raise ValueError(f"Unknown layout {layout}")
    expected = row["bands"] + (3 if layout.endswith("_RGB_HSI") else 0)
    if array.ndim != 3 or array.shape[-1] != expected:
        raise ValueError(f"{path}: shape {array.shape} != configured bands {row['bands']}")
    array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite cube: {path}")
    normalization = row.get("normalization", "divisor")
    if normalization == "frame_band_minmax_uint8":
        # Match DaSSP hsi3d.X2Cube: per-frame, per-band min/max followed by
        # uint8 quantization. For packed RGB+HSI, keep the RGB divisor path.
        offset = 3 if layout.endswith("_RGB_HSI") else 0
        # DaSSP X2Cube promotes the uint16 mosaic arithmetic to float64 via
        # its 1e-6 denominator. Float32 changes some uint8 truncation values.
        hsi = array[..., offset:].astype(np.float64)
        low = hsi.min(axis=(0, 1), keepdims=True)
        high = hsi.max(axis=(0, 1), keepdims=True)
        hsi = ((hsi - low) / (high - low + 1e-6) * 255).astype(np.uint8).astype(np.float32) / 255.
        array = np.concatenate((array[..., :offset] / float(row["divisor"]), hsi), axis=-1) if offset else hsi
    elif normalization == "divisor":
        array /= float(row["divisor"])
    else:
        raise ValueError(f"Unknown normalization: {normalization}")
    if "rgb_frames" in row:
        frame_key = str(path.resolve())
        rgb_map = row.get("_rgb_by_frame")
        if rgb_map is None:
            rgb_map = dict(zip(row["frames"], row["rgb_frames"]))
        rgb_path = rgb_map.get(frame_key)
        if rgb_path is None:
            raise ValueError(f"HSI frame has no aligned RGB pair: {path}")
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[:2] != array.shape[:2] or rgb.shape[-1] != 3:
            raise ValueError(f"RGB/HSI spatial or channel mismatch: {rgb_path}: {rgb.shape} vs {array.shape}")
        rgb = rgb.astype(np.float32) / float(row.get("rgb_divisor", 255))
        array = np.concatenate((rgb, array), axis=-1)
    if array.min() < -1e-5 or array.max() > 1.0001:
        raise ValueError(f"{path}: values outside [0,1]; check divisor")
    return np.clip(array, 0, 1)
