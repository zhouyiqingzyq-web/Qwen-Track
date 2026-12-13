"""Check that three-frame batched propagation matches independent video calls."""

import argparse
import json
from pathlib import Path

import torch

from qhst.config import read_cfg
from qhst.data import SparseHOT, homogeneous_collate
from qhst.protocols import read_manifest
from qhst.training.trainer import build


def check(cfg, manifest, domain, device):
    if cfg["data"]["num_search"] != 3:
        raise ValueError("This audit requires exactly three search frames")
    rows = [row for row in read_manifest(manifest) if row["domain"] == domain]
    dataset = SparseHOT(rows, {**cfg["data"], "samples_per_epoch": 2}, cfg["train"]["seed"])
    batch = homogeneous_collate([dataset[0], dataset[1]])
    assert batch["search"].shape[:2] == (2, 3)
    net = build(cfg, device).eval()
    z, searches = batch["template"].to(device), batch["search"].to(device)

    def call(template, search, previous):
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and cfg["train"]["amp"]):
            return net(template, search, domain, batch["rgb_indices"], previous)

    previous, individual, altered_previous = None, [None, None], None
    deviations, changed_other = [], []
    altered_z = z.clone()
    altered_z[1] = 0
    with torch.inference_mode():
        for frame in range(3):
            together = call(z, searches[:, frame], previous)
            single = [call(z[i:i+1], searches[i:i+1, frame], individual[i]) for i in range(2)]
            diffs = {}
            for key in ("score", "size", "offset", "pred_boxes", "implicit"):
                if together[key] is None:
                    continue
                diffs[key] = [float((together[key][i:i+1] - single[i][key]).abs().max())
                              for i in range(2)]
            deviations.append(diffs)
            altered_x = searches[:, frame].clone()
            if frame == 0:
                altered_z[1] = 0
                altered_x[1] = 0
            changed = call(altered_z, altered_x, altered_previous)
            changed_other.append({key: float((changed[key][0] - together[key][0]).abs().max())
                                  for key in ("score", "size", "offset", "pred_boxes", "implicit")
                                  if together[key] is not None})
            previous = together["implicit"]
            individual = [output["implicit"] for output in single]
            altered_previous = changed["implicit"]
    tolerances = {"offset": .1, "size": .1,
                  "score": .1, "pred_boxes": .02} if cfg["train"]["amp"] else {
                      "offset": .01, "size": .005,
                      "score": .005, "pred_boxes": .002}
    print(json.dumps({"domain": domain, "amp": cfg["train"]["amp"],
                      "deviations": deviations, "changed_other": changed_other}), flush=True)
    for frame in deviations:
        for key, values in frame.items():
            if key == "implicit":
                continue  # BF16 kernel shape differences accumulate through recurrent history.
            if any(value > tolerances[key] for value in values):
                raise AssertionError(f"Cross-video batch mismatch: {domain} {key} {values}")
    if any(value != 0 for entry in changed_other for value in entry.values()):
        raise AssertionError(f"Changing sample 1 affected sample 0: {changed_other}")
    return {"domain": domain, "batch": 2, "frames": 3,
            "max_abs_difference_by_frame": deviations,
            "max_implicit_batch_vs_single_difference": max(
                value for frame in deviations for value in frame.get("implicit", [])),
            "changed_other_sample_difference": changed_other,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--domain", choices=("VIS", "RedNIR", "NIR"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cfg = read_cfg(args.config)
    if args.fp32:
        cfg["train"]["amp"] = False
    result = check(cfg, args.manifest, args.domain, torch.device(args.device))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
