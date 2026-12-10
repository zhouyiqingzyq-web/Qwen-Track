"""Optimizer and optional epoch scheduler; defaults retain v0.1 behavior."""

import torch


def make_optimizer(model, cfg):
    train_cfg = cfg["train"]
    multipliers = train_cfg.get("lr_multipliers")
    if not multipliers:
        parameters = [param for param in model.parameters() if param.requires_grad]
        return torch.optim.AdamW(parameters, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    unknown = set(multipliers) - {name.split(".")[0] for name, _ in model.named_parameters()}
    if unknown:
        raise ValueError(f"Unknown optimizer group prefixes: {sorted(unknown)}")
    grouped = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            prefix = name.split(".")[0]
            multiplier = float(multipliers.get(prefix, 1.))
            if multiplier <= 0:
                raise ValueError(f"Invalid learning rate multiplier for {prefix}")
            grouped.setdefault(multiplier, []).append(param)
    groups = [{"params": params, "lr": train_cfg["lr"] * multiplier}
              for multiplier, params in sorted(grouped.items())]
    return torch.optim.AdamW(groups, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])


def make_scheduler(optimizer, cfg):
    spec = cfg["train"].get("scheduler")
    if spec is None:
        return None
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=spec["step_size"], gamma=spec["gamma"])
