"""Short real-data S3 training probe while a separate test process uses the GPU."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from qhst.config import read_cfg
from qhst.data import SparseHOT, homogeneous_collate
from qhst.protocols import read_manifest
from qhst.training.actor import backward_snippet
from qhst.training.optimizer import make_optimizer
from qhst.training.trainer import build, seed_all


def probe(config, manifest, domain, updates, report):
    cfg = read_cfg(config)
    if cfg["data"]["num_search"] != 3 or cfg["train"]["batch_size"] != 8 or cfg["train"]["accum"] != 1:
        raise ValueError("Probe requires S3, Batch 8, accumulation 1")
    seed_all(cfg["train"]["seed"])
    rows = [row for row in read_manifest(manifest) if row["domain"] == domain]
    data = {**cfg["data"], "samples_per_epoch": 8 * updates}
    loader = DataLoader(SparseHOT(rows, data, cfg["train"]["seed"]), batch_size=8,
                        num_workers=cfg["train"]["workers"], collate_fn=homogeneous_collate,
                        pin_memory=True)
    device = torch.device("cuda")
    net = build(cfg, device).train()
    optimizer = make_optimizer(net, cfg)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses, norms = [], []
    for index, batch in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        stats = backward_snippet(net, batch, device, cfg, 1, 0, index, collect_stats=True)
        norm = float(torch.nn.utils.clip_grad_norm_(
            (p for p in net.parameters() if p.requires_grad), cfg["train"]["clip"],
            error_if_nonfinite=True))
        optimizer.step()
        losses.append(stats["total"])
        norms.append(norm)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    result = {"domain": domain, "updates": updates, "samples": 8 * updates,
              "search_frames": 24 * updates, "seconds": seconds,
              "samples_per_second": 8 * updates / seconds,
              "search_frames_per_second": 24 * updates / seconds,
              "losses": losses, "gradient_norms": norms,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    report = Path(report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--domain", default="VIS")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.config, args.manifest, args.domain, args.updates, args.report)))


if __name__ == "__main__":
    main()
