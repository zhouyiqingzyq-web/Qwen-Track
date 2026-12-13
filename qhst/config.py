"""Configuration loading and validation shared by training and evaluation."""

from pathlib import Path

import yaml


def read_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a mapping")
    try:
        data, model, train = (cfg[k] for k in ("data", "model", "train"))
        if any(not isinstance(data[k], int) or data[k] < 32 or data[k] % 32
               for k in ("template_size", "search_size")):
            raise ValueError("Crop sizes must be divisible by 32")
        if (data["num_search"] < 1 or data["max_interval"] < data["num_search"]
                or not isinstance(train["batch_size"], int) or isinstance(train["batch_size"], bool)
                or train["batch_size"] < 1
                or train["accum"] < 1 or model["tokens"] < 1):
            raise ValueError("Invalid sample, batch, accumulation or token count")
        if not isinstance(model["domains"], dict) or not model["domains"]:
            raise ValueError("model.domains must be a nonempty mapping")
        if any(not isinstance(n, int) or n < 3 for n in model["domains"].values()):
            raise ValueError("Each domain must declare at least three bands")
        if model.get("spectral_condition_source", "fused") not in ("native", "fused"):
            raise ValueError("model.spectral_condition_source must be native or fused")
        if train["epochs"] < 1 or data["samples_per_epoch"] < 1:
            raise ValueError("epochs and samples_per_epoch must be positive")
        scheduler = train.get("scheduler")
        if scheduler is not None:
            if not isinstance(scheduler, dict):
                raise ValueError("scheduler must be a mapping")
            if scheduler.get("type") != "step" or scheduler.get("step_size", 0) < 1 or not 0 < scheduler.get("gamma", 0) <= 1:
                raise ValueError("scheduler requires type=step, step_size>=1 and 0<gamma<=1")
        if train.get("validation_policy", "internal") not in ("internal", "none"):
            raise ValueError("validation_policy must be internal or none")
        save_epochs = train.get("save_epochs", [])
        if (not isinstance(save_epochs, list) or any(not isinstance(n, int) or isinstance(n, bool)
                or n < 1 or n > train["epochs"] for n in save_epochs)):
            raise ValueError("save_epochs must list epoch numbers within the training run")
        if (not isinstance(train.get("save_every", 5), int) or isinstance(train.get("save_every", 5), bool)
                or train.get("save_every", 5) < 1):
            raise ValueError("save_every must be a positive integer")
        if not isinstance(train.get("save_adapter", False), bool):
            raise ValueError("save_adapter must be a boolean")
        if (not isinstance(train.get("print_interval", 50), int)
                or isinstance(train.get("print_interval", 50), bool)
                or train.get("print_interval", 50) < 1):
            raise ValueError("print_interval must be a positive integer")
        if train.get("checkpoint_layout", "legacy") not in ("legacy", "per_epoch"):
            raise ValueError("checkpoint_layout must be legacy or per_epoch")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing or invalid configuration field: {exc}") from exc
    return cfg
