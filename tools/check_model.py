"""Run a configured-frame gradient audit on synthetic or manifest-backed input."""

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


def component_name(name, domain):
    if not name.startswith("native.net."):
        return name.split(".", 1)[0]
    if name.startswith("native.net.box_head."):
        return "native.center_head"
    prefix = "native.net.backbone."
    if name.startswith(prefix + "prompt_hsi_blocks_new."):
        return "native.spectral_prompt"
    if name.startswith(prefix + "patch_embed_prompt_hsi."):
        return "native.patch_prompt"
    if name.startswith(prefix + "prompt_hsi_norms_new."):
        parts = name.split(".")
        if len(parts) < 8 or parts[5] not in ("parallel_conv", "bns"):
            raise ValueError(f"Unexpected DaSSP Domain Adapter parameter: {name}")
        active_index = {16: 0, 25: 1, 15: 2}[domain]
        return ("native.domain_adapter.active" if int(parts[6]) == active_index
                else "native.domain_adapter.inactive")
    return "native.frozen_backbone"


def component_report(model, domain):
    report = {}
    for name, parameter in model.named_parameters():
        key = component_name(name, model.domains[domain]) if model.mode == "official" else name.split(".", 1)[0]
        entry = report.setdefault(key, {"parameters": 0, "trainable": 0,
                                        "with_gradient": 0, "nonzero_gradient": 0})
        entry["parameters"] += parameter.numel()
        if parameter.requires_grad:
            entry["trainable"] += parameter.numel()
        if parameter.grad is not None:
            entry["with_gradient"] += parameter.numel()
            if torch.isfinite(parameter.grad).all():
                entry["nonzero_gradient"] += torch.count_nonzero(parameter.grad).item()
    return report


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
        frame_count = data["num_search"]
        searches = search[:, None].expand(-1, frame_count, -1, -1, -1)
        boxes = torch.tensor([[[.35, .35, .3, .3]] * frame_count], device=device)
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
    components = component_report(model, args.domain)
    missing = sorted(name for name in required_groups(model)
                     if name not in groups or groups[name]["nonzero_gradient"] == 0)
    required_native = ("native.domain_adapter.active", "native.spectral_prompt",
                       "native.patch_prompt", "native.center_head") if model.mode == "official" else ()
    missing_components = sorted(name for name in required_native
                                if name not in components or components[name]["nonzero_gradient"] == 0)
    inactive = components.get("native.domain_adapter.inactive", {})
    inactive_domain_has_gradient = bool(inactive.get("with_gradient", 0))
    # A nonzero gradient alone does not prove that the configured optimizer
    # actually updates a module. Snapshot only parameters with active grads.
    active = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if parameter.requires_grad and parameter.grad is not None
              and torch.count_nonzero(parameter.grad).item()}
    frozen_samples = {}
    frozen_versions = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            frozen_samples.setdefault(name.split(".", 1)[0], (name, parameter, parameter.detach().clone()))
            frozen_versions[name] = parameter._version
    optimizer = make_optimizer(model, cfg)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    frozen_excluded = all(id(p) not in optimizer_ids for p in model.parameters() if not p.requires_grad)
    optimizer.step()
    changed = {name.split(".", 1)[0] for name, parameter in model.named_parameters()
               if name in active and not torch.equal(active[name], parameter.detach())}
    unchanged_active = sorted({name.split(".", 1)[0] for name in active} - changed)
    changed_components = {component_name(name, model.domains[args.domain])
                          for name, parameter in model.named_parameters()
                          if model.mode == "official" and name in active
                          and not torch.equal(active[name], parameter.detach())}
    unchanged_components = sorted(set(required_native) - changed_components)
    frozen_unchanged = {group: torch.equal(before, parameter.detach())
                        for group, (_name, parameter, before) in frozen_samples.items()}
    all_frozen_versions_unchanged = all(parameter._version == frozen_versions[name]
                                        for name, parameter in model.named_parameters()
                                        if name in frozen_versions)
    report = {"mode": model.mode, "domain": args.domain, "device": str(device),
              "input_source": input_source, "search_frames": searches.shape[1],
              "frame_losses": losses, "groups": groups,
              "components": components, "missing_effective_components": missing_components,
              "unchanged_required_components": unchanged_components,
              "inactive_domain_has_gradient": inactive_domain_has_gradient,
              "frozen_excluded_from_optimizer": frozen_excluded,
              "total_parameters": sum(item["parameters"] for item in groups.values()),
              "trainable_parameters": sum(item["trainable"] for item in groups.values()),
              "missing_effective_groups": missing, "invalid_gradient_parameters": invalid,
              "optimizer_changed_groups": sorted(changed),
              "unchanged_active_groups": unchanged_active,
              "frozen_samples": {group: name for group, (name, _parameter, _before) in frozen_samples.items()},
              "frozen_samples_unchanged": frozen_unchanged}
    report["all_frozen_versions_unchanged"] = all_frozen_versions_unchanged
    if device.type == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if (invalid or missing or missing_components or unchanged_active or unchanged_components
            or inactive_domain_has_gradient or not frozen_excluded or not all(frozen_unchanged.values())
            or not all_frozen_versions_unchanged):
        raise RuntimeError(f"Gradient audit failed: invalid={invalid}, missing={missing}, "
                           f"missing_components={missing_components}, unchanged={unchanged_components}, "
                           f"inactive_domain={inactive_domain_has_gradient}, frozen_unchanged={frozen_unchanged}")
    return report


if __name__ == "__main__":
    main()
