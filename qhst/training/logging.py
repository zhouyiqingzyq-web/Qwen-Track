"""Append-only, sample-weighted training records and optional TensorBoard."""

import csv
import json
from pathlib import Path


class TrainingLogger:
    def __init__(self, output_dir, tensorboard=False):
        self.root = Path(output_dir)
        self.directory = self.root / "logs"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.root / "tensorboard")

    def message(self, line):
        print(line, flush=True)
        with (self.directory / "train.log").open("a") as handle:
            handle.write(line + "\n")

    def record(self, kind, record):
        stem = "batch_history" if kind == "batch" else "epoch_history"
        json_path = self.directory / (stem + ".jsonl")
        csv_path = self.directory / (stem + ".csv")
        with json_path.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        with csv_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(record)
        if self.writer is not None:
            step = record["global_step"] if kind == "batch" else record["epoch"]
            prefix = "train/batch" if kind == "batch" else "train/epoch"
            for key in ("loss_total", "loss_focal", "loss_l1", "loss_giou", "iou", "lr",
                        "gradient_norm", "samples_per_second", "search_frames_per_second"):
                if key in record and isinstance(record[key], (int, float)):
                    self.writer.add_scalar(prefix + "/" + key, record[key], step)
            self.writer.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()


def weighted_mean(totals, samples, key):
    return totals.get(key, 0.0) / max(samples, 1)
