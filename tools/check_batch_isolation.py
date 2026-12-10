"""Compare native/Qwen batched tracking with independent per-video calls."""

import argparse
import json
from pathlib import Path

import torch

from qhst.config import read_cfg
from qhst.data import SparseHOT, homogeneous_collate
from qhst.loss import tracking_loss
from qhst.protocols import read_manifest
from qhst.training.trainer import build


def check(cfg, manifest, domain, device):
    rows = [row for row in read_manifest(manifest) if row["domain"] == domain]
    if not rows:
        raise ValueError(f"No {domain} rows")
    data = {**cfg["data"], "samples_per_epoch": 2}
    dataset = SparseHOT(rows, data, cfg["train"]["seed"])
    batch = homogeneous_collate([dataset[0], dataset[1]])
    net = build(cfg, device).eval()
    z, x = batch["template"].to(device), batch["search"][:, 0].to(device)
    boxes = batch["boxes"][:, 0].to(device)
    torch.manual_seed(119)
    history = torch.randn(2, net.k, net.d, device=device)
    def call(za, xa, prev):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and cfg["train"]["amp"]):
            return net(za, xa, domain, batch["rgb_indices"], prev)
    with torch.inference_mode():
        together = call(z, x, history)
        alone = [call(z[i:i+1], x[i:i+1], history[i:i+1]) for i in range(2)]
        changed_history = history.clone()
        changed_history[1] += 100
        changed = call(z, x, changed_history)
        changed_z, changed_x = z.clone(), x.clone()
        changed_z[1] = 0
        changed_x[1] = 0
        changed_images = call(changed_z, changed_x, history)
        batched_loss = tracking_loss(together, boxes)
        individual_loss = torch.stack([tracking_loss(alone[i], boxes[i:i+1]) for i in range(2)]).mean()
    keys = ("score", "size", "offset", "pred_boxes", "implicit")
    differences = {}
    for key in keys:
        if together[key] is None:
            continue
        differences[key] = [float((together[key][i:i+1] - alone[i][key]).abs().max()) for i in range(2)]
    history_differences = {key: float((changed[key][0] - together[key][0]).abs().max())
                           for key in keys if together[key] is not None}
    image_differences = {key: float((changed_images[key][0] - together[key][0]).abs().max())
                         for key in keys if together[key] is not None}
    result = {"domain": domain, "batch": 2, "max_abs_differences": differences,
            "batched_loss": float(batched_loss), "separate_mean_loss": float(individual_loss),
            "history_sample_0_max_abs_differences": history_differences,
            "image_sample_0_max_abs_differences": image_differences}
    tolerances = ({"implicit": 0.15, "offset": 0.05, "size": 0.05,
                   "score": 0.05, "pred_boxes": 0.005} if cfg["train"]["amp"] else
                  {"implicit": 0.001, "offset": 0.003, "size": 0.002,
                   "score": 0.002, "pred_boxes": 0.001})
    for key in differences:
        for i in range(2):
            torch.testing.assert_close(together[key][i:i+1], alone[i][key],
                                       atol=tolerances[key], rtol=tolerances[key], msg=str(result))
        torch.testing.assert_close(changed[key][0], together[key][0], atol=0, rtol=0, msg=str(result))
        torch.testing.assert_close(changed_images[key][0], together[key][0], atol=0, rtol=0,
                                   msg=str(result))
    loss_tolerance = 0.02 if cfg["train"]["amp"] else 0.002
    torch.testing.assert_close(batched_loss, individual_loss, atol=loss_tolerance, rtol=loss_tolerance,
                               msg=str(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--domain", choices=("VIS", "RedNIR", "NIR"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true", help="Disable BF16 to distinguish precision from cross-video mixing")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cfg = read_cfg(args.config)
    if args.fp32:
        cfg["train"]["amp"] = False
    result = check(cfg, args.manifest, args.domain, torch.device(args.device))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
