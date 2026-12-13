"""Atomic epoch checkpoints and exact-config resume."""

from pathlib import Path
import hashlib
import json
import os
import random

import numpy as np
import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def link_checkpoint(source, destination):
    """Atomically point a stable name at one immutable epoch file on this filesystem."""
    source, destination = Path(source), Path(destination)
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        os.link(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, model, optimizer, scheduler, cfg, epoch, train_hash, val_hash=None, best_auc=None,
                    rng_by_rank=None, provenance=None):
    numpy_state = np.random.get_state()
    state = {
        "epoch": epoch, "config": cfg, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_rng": random.getstate(),
        "numpy_rng": (numpy_state[0], torch.from_numpy(numpy_state[1].astype(np.int64)),
                      numpy_state[2], numpy_state[3], numpy_state[4]),
        "train_manifest_sha256": train_hash, "val_manifest_sha256": val_hash,
        "best_auc": best_auc,
        "provenance": provenance or {},
    }
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if rng_by_rank is not None:
        state["rng_by_rank"] = rng_by_rank
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    torch.save(state, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def publish_epoch_checkpoint(directory, model, optimizer, scheduler, cfg, epoch, train_hash,
                             val_hash=None, best_auc=None, rng_by_rank=None, provenance=None):
    """Write once, verify, then publish a ready marker and cheap latest/final links."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    number = epoch + 1
    path = directory / f"QwenHSTrack_ep{number:04d}.pth.tar"
    ready = Path(str(path) + ".ready")
    if path.exists() or ready.exists():
        raise FileExistsError(f"Immutable epoch checkpoint already exists: {path}")
    save_checkpoint(path, model, optimizer, scheduler, cfg, epoch, train_hash,
                    val_hash, best_auc, rng_by_rank, provenance)
    fingerprint = sha256_file(path)
    marker = {"epoch": number, "checkpoint": path.name, "size_bytes": path.stat().st_size,
              "sha256": fingerprint, "train_manifest_sha256": train_hash,
              "provenance": provenance or {}}
    _atomic_json(ready, marker)
    link_checkpoint(path, directory.parent / "latest.pt")
    if number == cfg["train"]["epochs"]:
        link_checkpoint(path, directory.parent / "final.pt")
    return marker


def save_adapter_checkpoint(path, model, cfg, epoch, train_hash, val_hash=None):
    """Save only updated parameters for inference with the same frozen bases.

    This is not a resumable optimizer checkpoint. Loading first reconstructs
    DaSSP and Qwen from the exact configured base weights.
    """
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()
             if name in trainable_names}
    payload = {"format": "qhst_adapter_v1", "epoch": epoch, "config": cfg,
               "train_manifest_sha256": train_hash, "val_manifest_sha256": val_hash,
               "trainable_state": state}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def resume_checkpoint(path, model, optimizer, scheduler, cfg, device, train_hash, val_hash, rank=0, world_size=1):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != cfg:
        raise ValueError("Resume config differs; explicit migration required")
    if state.get("train_manifest_sha256", train_hash) != train_hash or state.get("val_manifest_sha256", val_hash) != val_hash:
        raise ValueError("Resume manifest differs from checkpoint")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        if "scheduler" not in state:
            raise ValueError("Checkpoint has no scheduler state")
        scheduler.load_state_dict(state["scheduler"])
    if (world_size > 1 and not state.get("rng_by_rank")) or (state.get("rng_by_rank") and len(state["rng_by_rank"]) != world_size):
        raise ValueError("Checkpoint lacks RNG state for this distributed world size")
    rng = state["rng_by_rank"][rank] if state.get("rng_by_rank") else {
        "torch": state["rng"], "cuda": state.get("cuda_rng", []),
        "python": state.get("python_rng"), "numpy": state.get("numpy_rng")}
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda" and rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    if rng.get("python") is not None:
        random.setstate(rng["python"])
    if rng.get("numpy") is not None:
        name, keys, pos, has_gauss, cached = rng["numpy"]
        np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    return state["epoch"] + 1, state.get("best_auc")
