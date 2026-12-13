"""Single-owner FIFO watcher for immutable, ready-marked epoch checkpoints."""

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from tools.summarize_epoch_results import summarize
from qhst.training.checkpoint import sha256_file


PATTERN = re.compile(r"QwenHSTrack_ep(\d{4})\.pth\.tar\.ready$")


def _atomic_json(path, payload):
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def scan_ready(run):
    found = []
    for ready in (run / "checkpoints").glob("*.ready"):
        match = PATTERN.fullmatch(ready.name)
        if match:
            number = int(match.group(1))
            checkpoint = ready.with_suffix("")
            marker = json.loads(ready.read_text())
            if marker["epoch"] != number or marker["checkpoint"] != checkpoint.name:
                raise ValueError(f"Bad ready marker: {ready}")
            if not checkpoint.is_file() or checkpoint.stat().st_size != marker["size_bytes"]:
                raise ValueError(f"Checkpoint missing or incomplete: {checkpoint}")
            found.append((number, checkpoint, ready, marker))
    return sorted(found)


def watch(run, manifest, device="cuda", poll_seconds=30, max_retries=3,
          expected_epochs=30, once=False, smoke_train=False, python=sys.executable,
          serial_after_epoch=None):
    run = Path(run)
    evaluation = run / "evaluation"
    results = run / "tracking_results"
    evaluation.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    lock = (evaluation / ".watch.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("Another watcher already owns this run") from exc
    retries_path = evaluation / "retries.json"
    retries = json.loads(retries_path.read_text()) if retries_path.exists() else {}
    manifest_sha = sha256_file(manifest)
    try:
        while True:
            ready_items = scan_ready(run)
            for epoch, checkpoint, ready, marker in ready_items:
                if (serial_after_epoch is not None and epoch > serial_after_epoch
                        and not (run / "training_complete.json").exists()):
                    break  # Keep all ready checkpoints queued while this GPU trains.
                if epoch > expected_epochs:
                    raise ValueError(f"Unexpected epoch {epoch} in {run}")
                destination = results / f"epoch_{epoch:04d}"
                complete = destination / "test_complete.json"
                if complete.exists():
                    info = json.loads(complete.read_text())
                    if (info["epoch"] != epoch or info["checkpoint_sha256"] != marker["sha256"]
                            or info["test_manifest_sha256"] != manifest_sha
                            or info.get("smoke_train", False) != smoke_train):
                        raise ValueError(f"Completed test does not match checkpoint: epoch {epoch}")
                    continue
                if destination.exists():
                    raise ValueError(f"Published directory without completion marker: {destination}")
                if int(retries.get(str(epoch), 0)) >= max_retries:
                    raise RuntimeError(f"Evaluation retries exhausted for epoch {epoch}")
                command = [python, "-m", "tools.evaluate_epoch", "--config", str(run / "config.yaml"),
                           "--manifest", str(manifest), "--checkpoint", str(checkpoint),
                           "--ready", str(ready), "--out", str(destination), "--device", device]
                if smoke_train:
                    command.append("--smoke-train")
                print(f"Evaluating epoch {epoch}: {checkpoint}", flush=True)
                try:
                    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
                    summarize(run)
                    retries.pop(str(epoch), None)
                    _atomic_json(retries_path, retries)
                except Exception as exc:
                    retries[str(epoch)] = int(retries.get(str(epoch), 0)) + 1
                    _atomic_json(retries_path, retries)
                    with (evaluation / "failures.jsonl").open("a") as handle:
                        handle.write(json.dumps({"epoch": epoch, "attempt": retries[str(epoch)],
                                                 "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                                 "error": str(exc), "traceback": traceback.format_exc()}) + "\n")
                    print(f"Epoch {epoch} evaluation failed, attempt {retries[str(epoch)]}: {exc}",
                          file=sys.stderr, flush=True)
                    # Preserve FIFO: retry this epoch before processing later ready weights.
                    break
            if once:
                return
            completed = {int(path.parent.name[-4:]) for path in results.glob("epoch_????/test_complete.json")}
            if (run / "training_complete.json").exists():
                if all(epoch in completed for epoch in range(1, expected_epochs + 1)):
                    print("All epoch evaluations complete", flush=True)
                    return
                exhausted = [epoch for epoch in range(1, expected_epochs + 1)
                             if epoch not in completed and int(retries.get(str(epoch), 0)) >= max_retries]
                if exhausted:
                    raise RuntimeError(f"Evaluation retries exhausted for epochs {exhausted}")
            time.sleep(poll_seconds)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--expected-epochs", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--smoke-train", action="store_true")
    parser.add_argument("--serial-after-epoch", type=int,
                        help="After this evaluated epoch, queue later weights until training_complete.json exists")
    args = parser.parse_args()
    watch(args.run, args.manifest, args.device, args.poll_seconds,
          args.max_retries, args.expected_epochs, args.once, args.smoke_train,
          serial_after_epoch=args.serial_after_epoch)


if __name__ == "__main__":
    main()
