"""Internal OPE metrics. Official benchmark parity must be checked separately."""

import numpy as np


PROTOCOL = ("qhst_ope_v1: sequence macro; 21 IoU thresholds [0,1], >=; "
            "51 center-distance thresholds [0,50] native pixels, <=; DP <=20")


def metrics(pred, gt, visible):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    visible = np.asarray(visible, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 2 or pred.shape[1] != 4 or visible.shape != (len(pred),):
        raise ValueError("Expected matching N×4 boxes and N visibility values")
    a, b = pred[visible], gt[visible]
    if not len(a):
        raise ValueError("No valid frames for evaluation")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a[:, 2:] <= 0).any() or (b[:, 2:] <= 0).any():
        raise ValueError("Visible boxes must be finite with positive width and height")
    intersection = np.maximum(np.minimum(a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:])
                              - np.maximum(a[:, :2], b[:, :2]), 0).prod(1)
    union = a[:, 2:].prod(1) + b[:, 2:].prod(1) - intersection
    iou = np.clip(intersection / np.maximum(union, 1e-8), 0, 1)
    distance = np.linalg.norm(a[:, :2] + a[:, 2:] / 2 - b[:, :2] - b[:, 2:] / 2, axis=1)
    thresholds = np.linspace(0, 1, 21)
    curve = (iou[:, None] >= thresholds[None, :]).mean(0)
    precision_thresholds = np.arange(51)
    precision_curve = (distance[:, None] <= precision_thresholds[None, :]).mean(0)
    return {"auc": float(curve.mean()), "dp20": float((distance <= 20).mean()),
            "success": curve.tolist(), "precision": precision_curve.tolist(),
            "frames": len(a)}
