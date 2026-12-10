"""Measure real HOT snippets and optimizer updates at a fixed effective batch."""

import argparse
import copy
import json
import subprocess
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


def gpu_snapshot(index):
    if index is None:
        return None
    result = subprocess.run(["nvidia-smi", "-i", str(index),
                             "--query-gpu=memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    used, utilization = [int(value.strip()) for value in result.stdout.strip().split(",")]
    return {"used_mib": used, "utilization_percent_snapshot": utilization}


def profile(cfg, manifest, out, steps, gpu_index):
    rows = read_manifest(manifest)
    results = []
    for size in (1, 2, 4, 8):
        accum = 8 // size
        local_cfg = copy.deepcopy(cfg)
        local_cfg["train"].update(batch_size=size, accum=accum)
        seed_all(local_cfg["train"]["seed"])
        model = build(local_cfg, torch.device("cuda"))
        model.train()
        optimizer = make_optimizer(model, local_cfg)
        for domain in ("VIS", "RedNIR", "NIR"):
            domain_rows = [row for row in rows if row["domain"] == domain]
            data_cfg = {**local_cfg["data"], "samples_per_epoch": size * accum * steps}
            dataset = SparseHOT(domain_rows, data_cfg, local_cfg["train"]["seed"])
            loader = DataLoader(dataset, batch_size=size, num_workers=local_cfg["train"]["workers"],
                                collate_fn=homogeneous_collate, pin_memory=True)
            iterator = iter(loader)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            load_seconds, losses, norms = 0., [], []
            gpu_start = gpu_snapshot(gpu_index)
            for update in range(steps):
                optimizer.zero_grad(set_to_none=True)
                for micro in range(accum):
                    load_start = time.perf_counter()
                    batch = next(iterator)
                    load_seconds += time.perf_counter() - load_start
                    losses.append(backward_snippet(model, batch, torch.device("cuda"), local_cfg,
                                                   accum, update, micro))
                norm = torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    local_cfg["train"]["clip"], error_if_nonfinite=True)
                norms.append(float(norm))
                optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            record = {"batch_size": size, "accum": accum, "effective_batch": 8,
                      "domain": domain, "updates": steps, "samples": 8 * steps,
                      "seconds": elapsed, "samples_per_second": 8 * steps / elapsed,
                      "search_frames_per_second": 16 * steps / elapsed,
                      "data_loader_seconds": load_seconds,
                      "iteration_seconds": elapsed / (accum * steps),
                      "mean_loss": sum(losses) / len(losses), "gradient_norms": norms,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                      "gpu_start": gpu_start, "gpu_end": gpu_snapshot(gpu_index)}
            results.append(record)
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(record), flush=True)
        del optimizer, model
        torch.cuda.empty_cache()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--gpu-index", type=int, default=2)
    args = parser.parse_args()
    if args.updates < 1 or not torch.cuda.is_available():
        raise ValueError("At least one real CUDA update is required")
    profile(read_cfg(args.config), args.manifest, args.out, args.updates, args.gpu_index)
