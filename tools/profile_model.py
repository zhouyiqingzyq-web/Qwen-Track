"""Measure synthetic model-forward latency and parameter size per HSI domain."""

import argparse
import json
import time
from pathlib import Path

import torch

from qhst.config import read_cfg
from qhst.training import build


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--domain", default="VIS")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    cfg = read_cfg(args.config)
    if args.domain not in cfg["model"]["domains"]:
        parser.error(f"Unknown domain {args.domain}; choose from {list(cfg['model']['domains'])}")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be positive")
    device = torch.device(args.device)
    model = build(cfg, device).eval()
    data = cfg["data"]
    bands = cfg["model"]["domains"][args.domain]
    template = torch.rand(1, bands, data["template_size"], data["template_size"], device=device)
    search = torch.rand(1, bands, data["search_size"], data["search_size"], device=device)
    indices = [0, bands // 2, bands - 1]
    samples = []
    with torch.inference_mode():
        previous = None
        for index in range(args.warmup + args.repeat):
            synchronize(device)
            start = time.perf_counter()
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and cfg["train"]["amp"]):
                output = model(template, search, args.domain, indices, previous)
            synchronize(device)
            duration = time.perf_counter() - start
            previous = output["implicit"] if output["implicit"] is not None else None
            if index >= args.warmup:
                samples.append(duration * 1000)
    report = {"measurement": "synthetic model forward only; excludes crop, image IO and decode",
              "mode": model.mode, "domain": args.domain, "device": str(device),
              "template_size": data["template_size"], "search_size": data["search_size"],
              "warmup": args.warmup, "repeat": args.repeat,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
              "latency_ms": {"mean": sum(samples) / len(samples), "min": min(samples), "max": max(samples)}}
    if device.type == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
