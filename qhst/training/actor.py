"""One sampled temporal snippet and its framewise tracking loss."""

import time

import torch

from qhst.loss import tracking_loss, tracking_loss_parts


def backward_snippet(model, batch, device, cfg, divisor, epoch, sample_index,
                     collect_stats=False):
    template = batch["template"].to(device)
    searches = batch["search"].to(device)
    boxes = batch["boxes"].to(device)
    previous = None
    frame_count = searches.shape[1]
    totals = []
    frame_stats = []
    timings = []
    for frame_index in range(frame_count):
        if collect_stats:
            if device.type == "cuda":
                starts = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                ends = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                starts[0].record()
            else:
                forward_start = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and cfg["train"].get("amp", True)):
            prediction = model(template, searches[:, frame_index], batch["domain"],
                               batch["rgb_indices"], previous)
            if collect_stats:
                parts = tracking_loss_parts(prediction, boxes[:, frame_index])
                loss = parts["total"]
            else:
                loss = tracking_loss(prediction, boxes[:, frame_index])
        if collect_stats:
            if device.type == "cuda":
                ends[0].record()
                starts[1].record()
            else:
                forward_seconds = time.perf_counter() - forward_start
                backward_start = time.perf_counter()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss {epoch}/{sample_index}/{frame_index}")
        (loss / (frame_count * divisor)).backward()
        totals.append(loss.detach())
        if collect_stats:
            frame_stats.append({key: value.detach() for key, value in parts.items()})
            if device.type == "cuda":
                ends[1].record()
                timings.append((starts, ends))
            else:
                timings.append((forward_seconds, time.perf_counter() - backward_start))
        previous = prediction["implicit"].detach() if prediction["implicit"] is not None else None
    if not collect_stats:
        return torch.stack(totals).mean().item()
    values = {key: torch.stack([item[key] for item in frame_stats]).mean().item()
              for key in ("total", "focal", "l1", "giou", "iou")}
    if device.type == "cuda":
        # The scalar transfer above synchronizes once after all three backwards.
        forward_seconds = sum(starts[0].elapsed_time(ends[0]) for starts, ends in timings) / 1000
        backward_seconds = sum(starts[1].elapsed_time(ends[1]) for starts, ends in timings) / 1000
    else:
        forward_seconds = sum(item[0] for item in timings)
        backward_seconds = sum(item[1] for item in timings)
    return {**values, "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "timing_source": "cuda_events" if device.type == "cuda" else "cpu_wall"}
