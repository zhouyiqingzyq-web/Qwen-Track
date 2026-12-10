"""Square crop geometry shared by dataset processing and online inference."""

import math

import cv2
import numpy as np
import torch


def crop(cube, center_box, size, factor, gt=None, rng=None, center_jitter=0., scale_jitter=0.):
    x, y, width, height = map(float, center_box)
    if not np.isfinite([x, y, width, height]).all() or min(width, height) <= 0:
        raise ValueError("Invalid crop box")
    cx, cy = x + width / 2, y + height / 2
    side = max(2., math.sqrt(width * height) * factor)
    if rng is not None:
        side *= math.exp(float(np.clip(rng.normal() * scale_jitter, -2, 2)))
        cx += float(rng.uniform(-.5, .5)) * math.sqrt(width * height) * center_jitter
        cy += float(rng.uniform(-.5, .5)) * math.sqrt(width * height) * center_jitter
    left, top, step = cx - side / 2, cy - side / 2, side / size
    matrix = np.array([[step, 0, left + step / 2 - .5], [0, step, top + step / 2 - .5]], np.float32)
    patch = np.stack([
        cv2.warpAffine(cube[:, :, channel], matrix, (size, size),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
        for channel in range(cube.shape[-1])
    ], axis=0)
    meta = np.array([left, top, side], np.float32)
    label = None if gt is None else (np.asarray(gt, np.float32) - np.array([left, top, 0, 0], np.float32)) / side
    return torch.from_numpy(patch), meta, label


def map_back(box, meta):
    result = np.asarray(box, np.float32) * meta[2]
    result[:2] += meta[:2]
    return result


def clip_box(box, height, width):
    x, y, box_width, box_height = map(float, box)
    x1 = np.clip(x, 0, max(width - 1, 0))
    y1 = np.clip(y, 0, max(height - 1, 0))
    x2 = np.clip(x + box_width, x1 + 1, width)
    y2 = np.clip(y + box_height, y1 + 1, height)
    return np.array([x1, y1, x2 - x1, y2 - y1], np.float32)
