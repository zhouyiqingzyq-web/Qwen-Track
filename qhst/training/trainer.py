"""Epoch training with optional validation and best-checkpoint selection."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from qhst.data import SparseHOT, DomainBatchSampler, homogeneous_collate
from qhst.model import TrackerNet
from qhst.protocols import check_rows, read_manifest, split_fingerprint, validate_disjoint
from .actor import backward_snippet
from .checkpoint import resume_checkpoint, save_checkpoint
from .distributed import barrier, cleanup, gather_rng, global_mean, setup
from .optimizer import make_optimizer, make_scheduler


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(cfg, device):
    # Load strict checkpoints on CPU, then cast frozen Qwen weights before the
    # first CUDA transfer. Moving FP32 Qwen to GPU and casting there doubles
    # the transient allocation for its large parameter tensors.
    net = TrackerNet(cfg)
    if device.type == "cuda" and cfg["train"].get("amp", True):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 not supported; disable amp")
        if net.use_vision:
            if net.mode == "official" and net.foundation.train_decoder:
                net.foundation.vision.to(dtype=torch.bfloat16)
            else:
                net.foundation.to(dtype=torch.bfloat16)
    return net.to(device)


def train(cfg, manifest, out, device, resume=None, val_manifest=None, stop_after_epoch=None):
    context, device = setup(device)
    try:
        return _train(cfg, manifest, out, device, resume, val_manifest, context, stop_after_epoch)
    finally:
        cleanup(context)


def _train(cfg, manifest, out, device, resume, val_manifest, context, stop_after_epoch=None):
    from qhst.evaluation.runner import evaluate_model

    train_cfg = cfg["train"]
    if stop_after_epoch is not None and not 1 <= stop_after_epoch <= train_cfg["epochs"]:
        raise ValueError("stop_after_epoch must fall within configured epochs")
    if val_manifest is not None and train_cfg.get("validation_policy") == "none":
        raise ValueError("This experiment forbids validation during training; use the official test split only after training")
    seed_all(train_cfg["seed"] + context.rank)
    rows = read_manifest(manifest)
    check_rows(rows, cfg)
    required_split = cfg["data"].get("required_train_split")
    if required_split is not None and any(row.get("source_split") != required_split for row in rows):
        raise ValueError(f"Training manifest must contain only source_split={required_split}")
    validation = read_manifest(val_manifest) if val_manifest is not None else None
    if validation is not None:
        check_rows(validation, cfg)
        validate_disjoint(rows, validation)
    train_hash = split_fingerprint(rows)
    val_hash = split_fingerprint(validation) if validation is not None else None
    dataset = SparseHOT(rows, cfg["data"], train_cfg["seed"])
    model = build(cfg, device)
    model.train()
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    start, best_auc = 0, None
    if resume is not None:
        start, best_auc = resume_checkpoint(resume, model, optimizer, scheduler, cfg, device,
                                            train_hash, val_hash, context.rank, context.world_size)
    forward_model = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                              find_unused_parameters=True) if context.enabled else model)
    output_dir = Path(out)
    if context.primary:
        output_dir.mkdir(parents=True, exist_ok=True)
        print("parameters", sum(p.numel() for p in model.parameters()),
              "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    barrier(context)
    for epoch in range(start, train_cfg["epochs"]):
        dataset.epoch = epoch
        batches = list(DomainBatchSampler(dataset, train_cfg["batch_size"], train_cfg["seed"],
                                          context.rank, context.world_size))
        if context.enabled:
            all_batch_count = len(DomainBatchSampler(dataset, train_cfg["batch_size"], train_cfg["seed"]))
            if all_batch_count % context.world_size:
                raise ValueError("Domain batches do not divide evenly across DDP ranks")
        loader = DataLoader(dataset, batch_sampler=batches, num_workers=train_cfg["workers"],
                            collate_fn=homogeneous_collate, pin_memory=device.type == "cuda",
                            persistent_workers=train_cfg["workers"] > 0)
        optimizer.zero_grad(set_to_none=True)
        losses, sample_count = 0., 0
        epoch_start = time.perf_counter()
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        for sample_index, batch in enumerate(loader):
            group_start = (sample_index // train_cfg["accum"]) * train_cfg["accum"]
            group_end = min(group_start + train_cfg["accum"], len(batches))
            group_samples = sum(len(indices) for indices in batches[group_start:group_end])
            count = batch["template"].shape[0]
            loss = backward_snippet(forward_model, batch, device, cfg,
                                    group_samples / count, epoch, sample_index)
            losses += loss * count
            sample_count += count
            if (sample_index + 1) % train_cfg["accum"] == 0 or sample_index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                               train_cfg["clip"], error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        mean_loss = global_mean(losses, sample_count, device, context)
        validation_auc = None
        if validation is not None and context.primary:
            summary = evaluate_model(model, cfg, validation, device)
            validation_auc = summary["overall"]["auc"]
            validation_dir = output_dir / "validation"
            validation_dir.mkdir(exist_ok=True)
            (validation_dir / f"epoch_{epoch + 1:04d}.json").write_text(json.dumps(summary, indent=2))
        if scheduler is not None:
            scheduler.step()
        rng_by_rank = gather_rng(context, device)
        is_best = context.primary and validation_auc is not None and (best_auc is None or validation_auc > best_auc)
        if is_best:
            best_auc = validation_auc
        if context.primary:
            save_checkpoint(output_dir / "latest.pt", model, optimizer, scheduler, cfg, epoch,
                            train_hash, val_hash, best_auc, rng_by_rank)
            epoch_number = epoch + 1
            if (epoch_number % train_cfg.get("save_every", 5) == 0
                    or epoch_number in train_cfg.get("save_epochs", [])):
                save_checkpoint(output_dir / f"epoch_{epoch_number:04d}.pt", model, optimizer,
                                scheduler, cfg, epoch, train_hash, val_hash, best_auc, rng_by_rank)
            if epoch_number == train_cfg["epochs"]:
                save_checkpoint(output_dir / "final.pt", model, optimizer, scheduler, cfg, epoch,
                                train_hash, val_hash, best_auc, rng_by_rank)
            if train_cfg.get("save_adapter", False):
                from .checkpoint import save_adapter_checkpoint
                save_adapter_checkpoint(output_dir / "adapter_latest.pt", model, cfg, epoch,
                                        train_hash, val_hash)
            if is_best:
                save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, cfg, epoch,
                                train_hash, val_hash, best_auc, rng_by_rank)
            record = {"epoch": epoch + 1, "loss": mean_loss,
                      "lr": [group["lr"] for group in optimizer.param_groups], "val_auc": validation_auc,
                      "samples": sample_count, "train_seconds": time.perf_counter() - epoch_start}
            if device.type == "cuda":
                record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            with (output_dir / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"epoch {epoch + 1} loss {record['loss']:.6f} val_auc {validation_auc}", flush=True)
        barrier(context)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            break
    return model
