"""Three-search-frame training, immutable checkpoints and watcher smoke path."""

import copy
import fcntl
import json
import subprocess
import sys

import numpy as np
import torch
import yaml

from qhst.config import read_cfg
from qhst.data import DomainBatchSampler, SparseHOT, homogeneous_collate
from qhst.protocols import read_manifest
from qhst.training import train
from qhst.training import actor
from tools.watch_checkpoints import watch


def _five_frame_manifest(tmp_path):
    frames = []
    for index in range(5):
        image = np.full((64, 80, 16), 0.1 + 0.1 * index, np.float32)
        path = tmp_path / f"frame_{index}.npy"
        np.save(path, image)
        frames.append(str(path))
    rows = [{"name": "VIS_train_smoke", "source_split": "train", "domain": "VIS",
             "bands": 16, "layout": "HWC", "divisor": 1,
             "rgb_indices": [0, 7, 15], "frames": frames,
             "boxes": [[20, 16, 12, 12]] * 5, "visible": [True] * 5}]
    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps(rows))
    return manifest


def test_three_search_frames_are_ordered_and_homogeneous(tmp_path):
    manifest = _five_frame_manifest(tmp_path)
    cfg = copy.deepcopy(read_cfg("configs/smoke.yaml"))["data"]
    cfg.update(num_search=3, max_interval=4, samples_per_epoch=4,
               center_jitter=0., scale_jitter=0.)
    dataset = SparseHOT(read_manifest(manifest), cfg, seed=7)
    batches = list(DomainBatchSampler(dataset, 2, 7))
    assert sum(map(len, batches)) == 4
    batch = homogeneous_collate([dataset[index] for index in batches[0]])
    assert batch["search"].shape == (2, 3, 16, 96, 96)
    means = batch["search"].mean(dim=(2, 3, 4))
    assert bool((means[:, 0] < means[:, 1]).all() and (means[:, 1] < means[:, 2]).all())


def test_three_frame_actor_stops_history_gradient(monkeypatch):
    class ThreeFrame(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(float(i + 1)))
                                                   for i in range(3)])
            self.calls = 0

        def forward(self, template, search, domain, rgb_indices, previous):
            index = self.calls
            self.calls += 1
            if index:
                assert previous is not None and previous.shape == (2, 1, 1)
                assert not previous.requires_grad
            value = self.weights[index]
            return {"value": value + (previous.sum() if previous is not None else 0),
                    "implicit": value.expand(2, 1, 1)}

    def parts(prediction, boxes):
        value = prediction["value"]
        return {"total": value, "focal": value, "l1": value * 0,
                "giou": value * 0, "iou": value.detach() * 0}

    monkeypatch.setattr(actor, "tracking_loss_parts", parts)
    model = ThreeFrame()
    batch = {"template": torch.zeros(2, 1, 32, 32),
             "search": torch.zeros(2, 3, 1, 32, 32),
             "boxes": torch.zeros(2, 3, 4), "domain": "VIS", "rgb_indices": [0, 0, 0]}
    stats = actor.backward_snippet(model, batch, torch.device("cpu"),
                                   {"train": {"amp": False}}, 1, 0, 0, collect_stats=True)
    assert model.calls == 3
    for weight in model.weights:
        torch.testing.assert_close(weight.grad, torch.tensor(1 / 3))
    assert stats["total"] > 0 and stats["timing_source"] == "cpu_wall"


def test_per_epoch_checkpoint_and_watcher_smoke(tmp_path):
    manifest = _five_frame_manifest(tmp_path)
    cfg = copy.deepcopy(read_cfg("configs/smoke.yaml"))
    cfg["data"].update(num_search=3, max_interval=4, samples_per_epoch=4,
                       center_jitter=0., scale_jitter=0.)
    cfg["train"].update(epochs=2, batch_size=2, accum=1, workers=0,
                        print_interval=1, checkpoint_layout="per_epoch", tensorboard=False,
                        validation_policy="none")
    config = tmp_path / "smoke.yaml"
    config.write_text(yaml.safe_dump(cfg))
    run = tmp_path / "run"
    train(cfg, manifest, run, torch.device("cpu"), stop_after_epoch=1)
    first = run / "checkpoints" / "QwenHSTrack_ep0001.pth.tar"
    ready = json.loads((run / "checkpoints" / (first.name + ".ready")).read_text())
    assert ready["size_bytes"] == first.stat().st_size
    assert (run / "latest.pt").stat().st_ino == first.stat().st_ino
    assert not (run / "training_complete.json").exists()
    train(cfg, manifest, run, torch.device("cpu"), resume=run / "latest.pt")
    second = run / "checkpoints" / "QwenHSTrack_ep0002.pth.tar"
    assert (run / "final.pt").stat().st_ino == second.stat().st_ino
    assert (run / "training_complete.json").exists()
    assert [json.loads(line)["epoch"] for line in (run / "history.jsonl").read_text().splitlines()] == [1, 2]
    watch(run, manifest, device="cpu", expected_epochs=2, once=True,
          smoke_train=True, python=sys.executable)
    assert sorted(path.name for path in (run / "tracking_results").glob("epoch_????")) == [
        "epoch_0001", "epoch_0002"]
    for epoch in (1, 2):
        result = run / "tracking_results" / f"epoch_{epoch:04d}"
        complete = json.loads((result / "test_complete.json").read_text())
        assert complete["epoch"] == epoch and complete["sequences"] == 1
        assert (result / "VIS_train_smoke.txt").exists()
    assert len((run / "evaluation" / "epoch_metrics.csv").read_text().splitlines()) == 3
    # Restart skips both immutable, already evaluated checkpoints.
    before = (run / "evaluation" / "epoch_metrics.csv").read_bytes()
    watch(run, manifest, device="cpu", expected_epochs=2, once=True,
          smoke_train=True, python=sys.executable)
    assert (run / "evaluation" / "epoch_metrics.csv").read_bytes() == before


def test_watcher_failure_retry_and_single_owner(tmp_path, monkeypatch):
    run = tmp_path / "run"
    checkpoint_dir = run / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "QwenHSTrack_ep0001.pth.tar"
    checkpoint.write_bytes(b"incomplete checkpoint for mocked evaluator")
    marker = {"checkpoint": checkpoint.name, "epoch": 1,
              "size_bytes": checkpoint.stat().st_size, "sha256": "mock"}
    (checkpoint_dir / (checkpoint.name + ".ready")).write_text(json.dumps(marker))
    (run / "config.yaml").write_text("model: {}\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]")

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(subprocess, "run", fail)
    watch(run, manifest, device="cpu", expected_epochs=1, once=True,
          max_retries=1, python=sys.executable)
    assert json.loads((run / "evaluation" / "retries.json").read_text()) == {"1": 1}
    assert len((run / "evaluation" / "failures.jsonl").read_text().splitlines()) == 1
    import pytest
    with pytest.raises(RuntimeError, match="retries exhausted"):
        watch(run, manifest, device="cpu", expected_epochs=1, once=True,
              max_retries=1, python=sys.executable)
    lock = (run / "evaluation" / ".watch.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another watcher"):
            watch(run, manifest, device="cpu", expected_epochs=1, once=True,
                  python=sys.executable)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def test_watcher_queues_ready_weights_without_interrupting_training(tmp_path, monkeypatch):
    run = tmp_path / "run"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    checkpoint = checkpoints / "QwenHSTrack_ep0001.pth.tar"
    checkpoint.write_bytes(b"checkpoint")
    (checkpoints / (checkpoint.name + ".ready")).write_text(json.dumps({
        "checkpoint": checkpoint.name, "epoch": 1,
        "size_bytes": checkpoint.stat().st_size, "sha256": "test-sha"}))
    (run / "config.yaml").write_text("model: {}\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append(command))

    watch(run, manifest, device="cpu", expected_epochs=1, once=True,
          serial_after_epoch=0, python=sys.executable)
    assert calls == []
    (run / "training_complete.json").write_text('{"epoch": 1}')
    watch(run, manifest, device="cpu", expected_epochs=1, once=True,
          serial_after_epoch=0, python=sys.executable)
    assert len(calls) == 1 and "tools.evaluate_epoch" in calls[0]
