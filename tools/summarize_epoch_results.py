"""Rebuild epoch metric tables and plots only from completed evaluations."""

import argparse
import csv
import json
import os
from pathlib import Path


FIELDS = ("Epoch", "Checkpoint", "VIS_AUC", "VIS_DP20", "RedNIR_AUC", "RedNIR_DP20",
          "NIR_AUC", "NIR_DP20", "Overall_AUC", "Overall_DP20", "FPS",
          "Sequences", "Frames", "Evaluation_Protocol", "Status")


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(content)
    os.replace(temp, path)


def summarize(run, make_plots=True):
    run = Path(run)
    rows = []
    for path in sorted((run / "tracking_results").glob("epoch_[0-9][0-9][0-9][0-9]")):
        completed = path / "test_complete.json"
        if not completed.exists():
            continue
        info = json.loads(completed.read_text())
        metrics = json.loads((path / "metrics.json").read_text())
        if info["epoch"] != int(path.name[-4:]) or info["evaluation_protocol"] != metrics["protocol"]:
            raise ValueError(f"Incomplete or inconsistent evaluation: {path}")
        domains = metrics["domains"]
        if set(domains) != {"VIS", "RedNIR", "NIR"} and not info.get("smoke_train", False):
            raise ValueError(f"Expected all three HOT2023 domains in {path}")
        row = {"Epoch": info["epoch"], "Checkpoint": f"QwenHSTrack_ep{info['epoch']:04d}.pth.tar",
               "VIS_AUC": domains.get("VIS", {}).get("auc"), "VIS_DP20": domains.get("VIS", {}).get("dp20"),
               "RedNIR_AUC": domains.get("RedNIR", {}).get("auc"),
               "RedNIR_DP20": domains.get("RedNIR", {}).get("dp20"),
               "NIR_AUC": domains.get("NIR", {}).get("auc"), "NIR_DP20": domains.get("NIR", {}).get("dp20"),
               "Overall_AUC": metrics["overall"]["auc"], "Overall_DP20": metrics["overall"]["dp20"],
               "FPS": metrics["overall"]["fps"], "Sequences": info["sequences"],
               "Frames": info["frames"], "Evaluation_Protocol": metrics["protocol"], "Status": "complete"}
        rows.append(row)
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write(run / "evaluation" / "epoch_metrics.csv", buffer.getvalue())
    _atomic_write(run / "evaluation" / "epoch_metrics.jsonl",
                  "".join(json.dumps(row) + "\n" for row in rows))
    if make_plots and rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return rows
        plots = [(["Overall_AUC", "VIS_AUC", "RedNIR_AUC", "NIR_AUC"], "auc_by_epoch.png", "AUC (0–1)"),
                 (["Overall_DP20", "VIS_DP20", "RedNIR_DP20", "NIR_DP20"], "dp20_by_epoch.png", "DP@20 (0–1)")]
        history = run / "logs" / "epoch_history.jsonl"
        if history.exists():
            training = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
            if training:
                for key, label, filename in (("loss_total", "Training loss", "training_loss.png"),
                                             ("iou", "Training IoU", "training_iou.png")):
                    fig, ax = plt.subplots()
                    ax.plot([item["epoch"] for item in training], [item[key] for item in training], marker="o")
                    ax.set(xlabel="Epoch", ylabel=label)
                    fig.savefig(run / "evaluation" / filename, bbox_inches="tight")
                    plt.close(fig)
        for keys, filename, label in plots:
            fig, ax = plt.subplots()
            for key in keys:
                values = [(item["Epoch"], item[key]) for item in rows if item[key] is not None]
                if values:
                    ax.plot(*zip(*values), marker="o", label=key)
            ax.set(xlabel="Epoch", ylabel=label)
            ax.legend()
            fig.savefig(run / "evaluation" / filename, bbox_inches="tight")
            plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    print(json.dumps({"completed_epochs": [row["Epoch"] for row in summarize(args.run)]}))


if __name__ == "__main__":
    main()
