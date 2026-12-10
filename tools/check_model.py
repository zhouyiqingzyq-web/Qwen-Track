"""Run a two-frame gradient audit on synthetic or manifest-backed input."""

import argparse
import json
from pathlib import Path

import torch

from qhst.config import read_cfg
from qhst.data import read_manifest, SparseHOT, homogeneous_collate
from qhst.loss import tracking_loss
from qhst.training import build
from qhst.training.optimizer import make_optimizer


def required_groups(model):
    required = {"native"}
    if model.use_vision:
        required.update(("views", "fusion", "fusion_gain"))
    if model.use_context:
        required.update(("history", "query", "initial", "context_out", "implicit_out", "context_gain"))
        if model.spectral_condition:
            required.update(("condition", "condition_gain"))
    if model.propagate and not model.use_context:
        required.update(("initial", "query", "local", "local_norm"))
    if model.use_context or model.propagate:
        required.update(("key", "rel_query", "rel_value", "mod_gain"))
    return required


def gradient_report(model):
    groups = {}
    invalid = []
    for name, parameter in model.named_parameters():
        key = name.split(".", 1)[0]
        entry = groups.setdefault(key, {"parameters": 0, "trainable": 0,
                                        "with_gradient": 0, "nonzero_gradient": 0})
        count = parameter.numel()
        entry["parameters"] += count
        if parameter.requires_grad:
            entry["trainable"] += count
        if parameter.grad is not None:
            entry["with_gradient"] += count
            if not parameter.requires_grad or not torch.isfinite(parameter.grad).all():
                invalid.append(name)
            else:
                entry["nonzero_gradient"] += torch.count_nonzero(parameter.grad).item()
    return groups, invalid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--domain", default="VIS")
    parser.add_argument("--manifest", type=Path, help="Use a real sequence instead of synthetic input")
    parser.add_argument("--report", type=Path, help="Write JSON parameter and gradient report")
    args = parser.parse_args(argv)
    cfg = read_cfg(args.config)
    if args.domain not in cfg["model"]["domains"]:
        parser.error(f"Unknown domain {args.domain}; choose from {list(cfg['model']['domains'])}")
    device = torch.device(args.device)
    torch.manual_seed(cfg["train"].get("seed", 0))
    model = build(cfg, device)
    model.train()
    data = cfg["data"]
    bands = cfg["model"]["domains"][args.domain]
    if args.manifest:
        rows = [row for row in read_manifest(args.manifest) if row["domain"] == args.domain]
        if not rows:
            raise ValueError(f"No {args.domain} sequence in {args.manifest}")
        snippet = homogeneous_collate([SparseHOT(rows, data, seed=cfg["train"].get("seed", 0))[0]])
        template = snippet["template"].to(device)
        searches = snippet["search"].to(device)
        boxes = snippet["boxes"].to(device)
        rgb_indices = snippet["rgb_indices"]
        input_source = str(args.manifest)
    else:
        template = torch.rand(1, bands, data["template_size"], data["template_size"], device=device)
        search = torch.rand(1, bands, data["search_size"], data["search_size"], device=device)
        searches = search[:, None].expand(-1, 2, -1, -1, -1)
        boxes = torch.tensor([[[.35, .35, .3, .3]] * 2], device=device)
        rgb_indices = [0, bands // 2, bands - 1]
        input_source = "synthetic"
    model.zero_grad(set_to_none=True)
    previous = None
    losses = []
    for frame_index in range(searches.shape[1]):
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and cfg["train"]["amp"]):
            output = model(template, searches[:, frame_index], args.domain, rgb_indices, previous)
            loss = tracking_loss(output, boxes[:, frame_index])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Tracking loss is not finite for {input_source}, frame {frame_index}")
        loss.backward()
        losses.append(float(loss.detach()))
        previous = output["implicit"].detach() if output["implicit"] is not None else None
    groups, invalid = gradient_report(model)
    missing = sorted(name for name in required_groups(model)
                     if name not in groups or groups[name]["nonzero_gradient"] == 0)
    # A nonzero gradient alone does not prove that the configured optimizer
    # actually updates a module. Snapshot only parameters with active grads.
    active = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if parameter.requires_grad and parameter.grad is not None
              and torch.count_nonzero(parameter.grad).item()}
    frozen_samples = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            frozen_samples.setdefault(name.split(".", 1)[0], (name, parameter, parameter.detach().clone()))
    make_optimizer(model, cfg).step()
    changed = {name.split(".", 1)[0] for name, parameter in model.named_parameters()
               if name in active and not torch.equal(active[name], parameter.detach())}
    unchanged_active = sorted({name.split(".", 1)[0] for name in active} - changed)
    frozen_unchanged = {group: torch.equal(before, parameter.detach())
                        for group, (_name, parameter, before) in frozen_samples.items()}
    report = {"mode": model.mode, "domain": args.domain, "device": str(device),
              "input_source": input_source, "search_frames": searches.shape[1],
              "frame_losses": losses, "groups": groups,
              "total_parameters": sum(item["parameters"] for item in groups.values()),
              "trainable_parameters": sum(item["trainable"] for item in groups.values()),
              "missing_effective_groups": missing, "invalid_gradient_parameters": invalid,
              "optimizer_changed_groups": sorted(changed),
              "unchanged_active_groups": unchanged_active,
              "frozen_samples": {group: name for group, (name, _parameter, _before) in frozen_samples.items()},
              "frozen_samples_unchanged": frozen_unchanged}
    if device.type == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if invalid or missing or unchanged_active or not all(frozen_unchanged.values()):
        raise RuntimeError(f"Gradient audit failed: invalid={invalid}, missing={missing}, "
                           f"unchanged={unchanged_active}, frozen_unchanged={frozen_unchanged}")
    return report


if __name__ == "__main__":
    main()
