"""Epoch training with optional validation and best-checkpoint selection."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from qhst.data import SparseHOT, homogeneous_collate
from qhst.model import TrackerNet
from qhst.protocols import check_rows, read_manifest, split_fingerprint, validate_disjoint
from .actor import backward_snippet
from .checkpoint import resume_checkpoint, save_checkpoint
from .distributed import barrier, cleanup, gather_rng, global_mean, sampler, setup
from .optimizer import make_optimizer, make_scheduler


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(cfg, device):
    net = TrackerNet(cfg).to(device)
    if device.type == "cuda" and cfg["train"].get("amp", True):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 not supported; disable amp")
        if net.use_vision:
            if net.mode == "official" and net.foundation.train_decoder:
                net.foundation.vision.to(dtype=torch.bfloat16)
            else:
                net.foundation.to(dtype=torch.bfloat16)
    return net


def train(cfg, manifest, out, device, resume=None, val_manifest=None):
    context, device = setup(device)
    try:
        return _train(cfg, manifest, out, device, resume, val_manifest, context)
    finally:
        cleanup(context)


def _train(cfg, manifest, out, device, resume, val_manifest, context):
    from qhst.evaluation.runner import evaluate_model

    train_cfg = cfg["train"]
    seed_all(train_cfg["seed"] + context.rank)
    rows = read_manifest(manifest)
    check_rows(rows, cfg)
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
        distributed_sampler = sampler(dataset, context, train_cfg["seed"])
        if distributed_sampler is not None:
            distributed_sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_size=train_cfg["batch_size"], num_workers=train_cfg["workers"],
                            collate_fn=homogeneous_collate, pin_memory=device.type == "cuda",
                            sampler=distributed_sampler, shuffle=False)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for sample_index, batch in enumerate(loader):
            remaining = len(loader) - (sample_index // train_cfg["accum"]) * train_cfg["accum"]
            divisor = min(train_cfg["accum"], remaining)
            losses.append(backward_snippet(forward_model, batch, device, cfg, divisor, epoch, sample_index))
            if (sample_index + 1) % train_cfg["accum"] == 0 or sample_index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                               train_cfg["clip"], error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        mean_loss = global_mean(sum(losses), len(losses), device, context)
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
            if is_best:
                save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, cfg, epoch,
                                train_hash, val_hash, best_auc, rng_by_rank)
            record = {"epoch": epoch + 1, "loss": mean_loss,
                      "lr": [group["lr"] for group in optimizer.param_groups], "val_auc": validation_auc}
            with (output_dir / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"epoch {epoch + 1} loss {record['loss']:.6f} val_auc {validation_auc}", flush=True)
        barrier(context)
    return model
