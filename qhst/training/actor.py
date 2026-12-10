"""One sampled temporal snippet and its framewise tracking loss."""

import torch

from qhst.loss import tracking_loss


def backward_snippet(model, batch, device, cfg, divisor, epoch, sample_index):
    template = batch["template"].to(device)
    searches = batch["search"].to(device)
    boxes = batch["boxes"].to(device)
    previous = None
    frame_count = searches.shape[1]
    total = 0.
    for frame_index in range(frame_count):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and cfg["train"].get("amp", True)):
            prediction = model(template, searches[:, frame_index], batch["domain"],
                               batch["rgb_indices"], previous)
            loss = tracking_loss(prediction, boxes[:, frame_index])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss {epoch}/{sample_index}/{frame_index}")
        (loss / (frame_count * divisor)).backward()
        total += loss.item() / frame_count
        previous = prediction["implicit"].detach() if prediction["implicit"] is not None else None
    return total
