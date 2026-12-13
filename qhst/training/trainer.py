"""Epoch training with optional validation and best-checkpoint selection."""

import json
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from qhst.data import SparseHOT, DomainBatchSampler, homogeneous_collate
from qhst.model import TrackerNet
from qhst.protocols import check_rows, read_manifest, split_fingerprint, validate_disjoint
from .actor import backward_snippet
from .checkpoint import (publish_epoch_checkpoint, resume_checkpoint, save_checkpoint,
                         sha256_file)
from .distributed import barrier, cleanup, gather_rng, global_mean, setup
from .optimizer import make_optimizer, make_scheduler
from .logging import TrainingLogger, weighted_mean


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
    per_epoch = train_cfg.get("checkpoint_layout", "legacy") == "per_epoch"
    logger = None
    provenance = {}
    if context.primary:
        output_dir.mkdir(parents=True, exist_ok=True)
        if per_epoch:
            provenance = {"train_manifest_file_sha256": sha256_file(manifest)}
            if cfg["model"]["mode"] == "official":
                source = Path(cfg["model"]["dassp"]["checkpoint"])
                provenance.update(dassp_initial_checkpoint=str(source),
                                  dassp_initial_sha256=sha256_file(source))
            config_file = output_dir / "config.yaml"
            if config_file.exists() and yaml.safe_load(config_file.read_text()) != cfg:
                raise ValueError("Output directory contains a different training configuration")
            if not config_file.exists():
                config_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
        logger = TrainingLogger(output_dir, train_cfg.get("tensorboard", False))
        logger.message("parameters {} trainable {}".format(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad)))
    global_step = 0
    if context.primary and (output_dir / "logs" / "batch_history.jsonl").exists():
        with (output_dir / "logs" / "batch_history.jsonl").open() as handle:
            for line in handle:
                if line.strip():
                    global_step = max(global_step, json.loads(line)["global_step"])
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
        epoch_totals = {key: 0.0 for key in ("total", "focal", "l1", "giou", "iou")}
        window_totals = {key: 0.0 for key in epoch_totals}
        window_samples, window_batches = 0, 0
        window_data, window_forward, window_backward = 0.0, 0.0, 0.0
        epoch_start = time.perf_counter()
        window_start = epoch_start
        fetch_start = epoch_start
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        for sample_index, batch in enumerate(loader):
            data_seconds = time.perf_counter() - fetch_start  # CPU DataLoader wait, not CUDA kernel time.
            group_start = (sample_index // train_cfg["accum"]) * train_cfg["accum"]
            group_end = min(group_start + train_cfg["accum"], len(batches))
            group_samples = sum(len(indices) for indices in batches[group_start:group_end])
            count = batch["template"].shape[0]
            stats = backward_snippet(forward_model, batch, device, cfg,
                                     group_samples / count, epoch, sample_index,
                                     collect_stats=True)
            losses += stats["total"] * count
            sample_count += count
            window_samples += count
            window_batches += 1
            window_data += data_seconds
            window_forward += stats["forward_seconds"]
            window_backward += stats["backward_seconds"]
            for key in epoch_totals:
                epoch_totals[key] += stats[key] * count
                window_totals[key] += stats[key] * count
            gradient_norm = None
            if (sample_index + 1) % train_cfg["accum"] == 0 or sample_index + 1 == len(loader):
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    train_cfg["clip"], error_if_nonfinite=True))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if context.primary and ((sample_index + 1) % train_cfg.get("print_interval", 50) == 0
                                    or sample_index + 1 == len(loader)):
                now = time.perf_counter()
                elapsed = max(now - window_start, 1e-9)
                done = sample_index + 1
                record = {"epoch": epoch + 1, "batch": done, "total_batches": len(loader),
                          "global_step": global_step, "domain": batch["domain"],
                          "samples": window_samples, "search_frames": window_samples * cfg["data"]["num_search"],
                          "samples_per_second": window_samples / elapsed,
                          "search_frames_per_second": window_samples * cfg["data"]["num_search"] / elapsed,
                          "data_seconds": window_data / window_batches,
                          "forward_seconds": window_forward / window_batches,
                          "backward_seconds": window_backward / window_batches,
                          "total_seconds": elapsed / window_batches,
                          "timing_source": stats["timing_source"],
                          "loss_total": weighted_mean(window_totals, window_samples, "total"),
                          "loss_focal": weighted_mean(window_totals, window_samples, "focal"),
                          "loss_l1": weighted_mean(window_totals, window_samples, "l1"),
                          "loss_giou": weighted_mean(window_totals, window_samples, "giou"),
                          "iou": weighted_mean(window_totals, window_samples, "iou"),
                          "lr": optimizer.param_groups[0]["lr"],
                          "gradient_norm": gradient_norm,
                          "gpu_allocated_bytes": torch.cuda.memory_allocated(device) if device.type == "cuda" else 0,
                          "gpu_reserved_bytes": torch.cuda.memory_reserved(device) if device.type == "cuda" else 0,
                          "eta_seconds": (len(loader) - done) * (now - epoch_start) / done}
                logger.record("batch", record)
                logger.message(
                    f"[train: {epoch + 1}, {done} / {len(loader)}] Domain: {batch['domain']} "
                    f"FPS(samples): {record['samples_per_second']:.2f}, FPS(search): {record['search_frames_per_second']:.2f}, "
                    f"DataTime: {record['data_seconds']:.3f}, ForwardTime({stats['timing_source']}): {record['forward_seconds']:.3f}, "
                    f"BackwardTime: {record['backward_seconds']:.3f}, TotalTime: {record['total_seconds']:.3f}, "
                    f"Loss/total: {record['loss_total']:.5f}, Loss/giou: {record['loss_giou']:.5f}, "
                    f"Loss/l1: {record['loss_l1']:.5f}, Loss/location: {record['loss_focal']:.5f}, "
                    f"IoU: {record['iou']:.5f}, LR: {record['lr']:.6g}, GradNorm: {gradient_norm}, "
                    f"GPU allocated/reserved: {record['gpu_allocated_bytes']}/{record['gpu_reserved_bytes']} bytes, "
                    f"ETA: {record['eta_seconds']:.0f}s")
                window_totals = {key: 0.0 for key in epoch_totals}
                window_samples, window_batches = 0, 0
                window_data, window_forward, window_backward = 0.0, 0.0, 0.0
                window_start = now
            fetch_start = time.perf_counter()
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
            epoch_number = epoch + 1
            if per_epoch:
                publish_epoch_checkpoint(output_dir / "checkpoints", model, optimizer, scheduler,
                                         cfg, epoch, train_hash, val_hash, best_auc, rng_by_rank,
                                         provenance)
            else:
                save_checkpoint(output_dir / "latest.pt", model, optimizer, scheduler, cfg, epoch,
                                train_hash, val_hash, best_auc, rng_by_rank)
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
                      "samples": sample_count, "train_seconds": time.perf_counter() - epoch_start,
                      "loss_focal": weighted_mean(epoch_totals, sample_count, "focal"),
                      "loss_l1": weighted_mean(epoch_totals, sample_count, "l1"),
                      "loss_giou": weighted_mean(epoch_totals, sample_count, "giou"),
                      "iou": weighted_mean(epoch_totals, sample_count, "iou")}
            if device.type == "cuda":
                record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            with (output_dir / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            logger.record("epoch", {"epoch": epoch_number, "global_step": global_step,
                                    "samples": sample_count, "loss_total": mean_loss,
                                    "loss_focal": record["loss_focal"], "loss_l1": record["loss_l1"],
                                    "loss_giou": record["loss_giou"], "iou": record["iou"],
                                    "lr": optimizer.param_groups[0]["lr"],
                                    "train_seconds": record["train_seconds"],
                                    "peak_allocated_bytes": record.get("peak_allocated_bytes", 0),
                                    "peak_reserved_bytes": record.get("peak_reserved_bytes", 0)})
            logger.message(f"epoch {epoch + 1} loss {record['loss']:.6f} IoU {record['iou']:.6f} val_auc {validation_auc}")
        barrier(context)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            break
    if context.primary:
        if start < train_cfg["epochs"] and stop_after_epoch is None:
            (output_dir / "training_complete.json").write_text(json.dumps({
                "epoch": train_cfg["epochs"], "train_manifest_sha256": train_hash,
                "config": "config.yaml" if per_epoch else None}) + "\n")
        logger.close()
    return model
