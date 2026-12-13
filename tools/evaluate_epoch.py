"""Evaluate one immutable epoch checkpoint and publish complete results atomically."""

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

from qhst.config import read_cfg
from qhst.evaluation.runner import evaluate_model
from qhst.protocols import read_manifest, split_fingerprint
from qhst.training.checkpoint import sha256_file
from qhst.training.trainer import build
from tools.verify_hot2023_predictions import verify


def _write_curve(path, thresholds, summary, key):
    domains = sorted(summary["domains"])
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threshold", "overall", *domains])
        for index, threshold in enumerate(thresholds):
            writer.writerow([threshold, summary["overall"][key][index],
                             *[summary["domains"][name][key][index] for name in domains]])


def _plot_curve(path, thresholds, summary, key, xlabel):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axes = plt.subplots()
    axes.plot(thresholds, summary["overall"][key], label="Overall")
    for domain, values in sorted(summary["domains"].items()):
        axes.plot(thresholds, values[key], label=domain)
    axes.set(xlabel=xlabel, ylabel="Fraction (0–1)", ylim=(0, 1))
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def evaluate_epoch(config, manifest, checkpoint, ready, out, device="cuda", smoke_train=False):
    cfg = read_cfg(config)
    checkpoint, ready, out = Path(checkpoint), Path(ready), Path(out)
    marker = json.loads(ready.read_text())
    if checkpoint.name != marker["checkpoint"] or checkpoint.stat().st_size != marker["size_bytes"]:
        raise ValueError("Checkpoint does not match its ready marker")
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != marker["sha256"]:
        raise ValueError("Checkpoint SHA256 differs from ready marker")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["config"] != cfg or saved["epoch"] + 1 != marker["epoch"]:
        raise ValueError("Checkpoint epoch or full configuration differs")
    rows = read_manifest(manifest)
    expected_split = "train" if smoke_train else "test"
    if any(row.get("source_split") != expected_split for row in rows):
        raise ValueError(f"Expected only {expected_split} sequences")
    if not smoke_train and (len(rows), sum(len(row["frames"]) for row in rows)) != (87, 28430):
        raise ValueError("Official HOT2023 test manifest must contain 87 sequences and 28,430 frames")
    manifest_meaning_sha = split_fingerprint(rows)
    if not smoke_train and saved.get("train_manifest_sha256") == manifest_meaning_sha:
        raise ValueError("Test manifest equals training manifest")
    if out.exists():
        raise FileExistsError(f"Published evaluation already exists: {out}")
    stage = out.with_name(out.name + ".tmp")
    if stage.exists():
        shutil.rmtree(stage)  # Only this evaluator's unpublished staging directory.
    stage.mkdir(parents=True)
    try:
        with (stage / "test.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                print(f"epoch={marker['epoch']} checkpoint_sha256={checkpoint_sha}", file=log, flush=True)
                net = build(cfg, torch.device(device))
                net.load_state_dict(saved["model"], strict=True)
                del saved
                summary = evaluate_model(net, cfg, rows, torch.device(device), stage)
                del net
                check = verify(manifest, stage, expected_split=expected_split)
                with (stage / "sequence_metrics.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["name", "domain", "auc", "dp20", "fps", "frames"])
                    writer.writeheader()
                    for item in summary["sequences"]:
                        writer.writerow({key: item[key] for key in writer.fieldnames})
                _write_curve(stage / "success_curve.csv", [n / 20 for n in range(21)], summary, "success")
                _write_curve(stage / "precision_curve.csv", list(range(51)), summary, "precision")
                _plot_curve(stage / "success_curve.png", [n / 20 for n in range(21)],
                            summary, "success", "IoU threshold")
                _plot_curve(stage / "precision_curve.png", list(range(51)),
                            summary, "precision", "Center error threshold (native pixels)")
                complete = {"epoch": marker["epoch"], "checkpoint_sha256": checkpoint_sha,
                            "test_manifest_sha256": sha256_file(manifest),
                            "test_manifest_meaning_sha256": manifest_meaning_sha,
                            "test_config": {"hann": cfg["test"]["hann"],
                                            "include_initial": cfg["test"]["include_initial"]},
                            "evaluation_protocol": summary["protocol"],
                            "sequences": check["sequences"], "frames": check["frames"],
                            "overall_auc": summary["overall"]["auc"],
                            "overall_dp20": summary["overall"]["dp20"],
                            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "smoke_train": smoke_train}
                (stage / "test_complete.json").write_text(json.dumps(complete, indent=2) + "\n")
                print(json.dumps(complete), file=log, flush=True)
            except Exception:
                traceback.print_exc(file=log)
                raise
        os.replace(stage, out)
        return complete
    except Exception:
        # Keep the staging directory and traceback for diagnosis; a retry clears it.
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ready", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-train", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate_epoch(args.config, args.manifest, args.checkpoint,
                                    args.ready, args.out, args.device, args.smoke_train)))


if __name__ == "__main__":
    main()
