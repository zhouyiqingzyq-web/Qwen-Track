"""End-to-end checks for the new protocol, validation and checkpoint boundaries."""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from lib.models.qwenhstrack import TrackerNet as LibTrackerNet
from lib.test.analysis import load_summary
from lib.test.tracker import OnlineTracker as LibOnlineTracker
from lib.train.data import SparseHOT as LibSparseHOT
from qhst.config import read_cfg
from qhst.evaluation import evaluate
from qhst.evaluation import OnlineTracker
from qhst.data import SparseHOT, DomainBatchSampler, homogeneous_collate
from qhst.model import TrackerNet
from qhst.protocols import read_cube, read_manifest, split_fingerprint, validate_disjoint
from qhst.training import train
from qhst.training.checkpoint import resume_checkpoint, save_adapter_checkpoint, save_checkpoint
from qhst.training.distributed import DistributedContext, gather_rng
from qhst.training.optimizer import make_optimizer, make_scheduler
from tracking.test import main as run_test_cli
from tracking.train import main as train_main
from tools.build_manifest import load_boxes, safe_name
from tools.audit_split_content import audit as audit_split_content


def _manifest(tmp_path, split):
    folder = tmp_path / split
    folder.mkdir()
    frames = []
    for index in range(3):
        cube = np.zeros((64, 80, 16), np.float32)
        cube[16:28, 20 + index:32 + index] = .8
        frame = folder / f"{index:04d}.npy"
        np.save(frame, cube)
        frames.append(str(frame))
    rows = [{"name": split, "domain": "VIS", "bands": 16, "layout": "HWC", "divisor": 1,
             "rgb_indices": [0, 7, 15], "frames": frames,
             "boxes": [[20 + index, 16, 12, 12] for index in range(3)]}]
    path = tmp_path / f"{split}.json"
    path.write_text(json.dumps(rows))
    return path


def test_domain_batches_preserve_draws_and_isolate_samples(tmp_path):
    rows = []
    for domain, bands in (("VIS", 16), ("RedNIR", 15), ("NIR", 25)):
        folder = tmp_path / domain
        folder.mkdir()
        frames = []
        for frame_index in range(4):
            path = folder / f"{frame_index}.npy"
            np.save(path, np.full((64, 80, bands), frame_index + 1, np.float32) / 10)
            frames.append(str(path))
        rows.append({"name": domain, "domain": domain, "bands": bands, "layout": "HWC",
                     "divisor": 1, "rgb_indices": [0, bands // 2, bands - 1],
                     "frames": frames, "boxes": [[20, 16, 12, 12]] * 4,
                     "visible": [True] * 4})
    config = {"num_search": 2, "max_interval": 3, "samples_per_epoch": 29,
              "template_size": 64, "template_factor": 2.0, "search_size": 64,
              "search_factor": 4.0, "center_jitter": 0., "scale_jitter": 0.}
    dataset = SparseHOT(rows, config, 17)
    batches = list(DomainBatchSampler(dataset, 4, 17))
    assert sorted(index for batch in batches for index in batch) == list(range(29))
    assert all(len({dataset.domain_key(index) for index in batch}) == 1 for batch in batches)
    assert any(len(batch) < 4 for batch in batches)
    for batch in batches:
        collated = homogeneous_collate([dataset[index] for index in batch])
        assert collated["template"].shape[0] == len(batch)
        assert collated["template"].shape[1] == rows[[row["domain"] for row in rows].index(collated["domain"])]["bands"]


def test_split_audit_and_invisible_box_fingerprint(tmp_path):
    train_path = _manifest(tmp_path, "train")
    val_path = _manifest(tmp_path, "val")
    train_rows, val_rows = read_manifest(train_path), read_manifest(val_path)
    validate_disjoint(train_rows, val_rows)
    assert split_fingerprint(train_rows) == split_fingerprint(read_manifest(train_path))
    assert split_fingerprint(train_rows) != split_fingerprint(val_rows)
    train_rows[0]["boxes"][1] = [np.nan, np.nan, np.nan, np.nan]
    train_rows[0]["visible"][1] = False
    assert len(split_fingerprint(train_rows)) == 64


def test_content_audit_finds_copied_frame_with_different_path(tmp_path):
    train_file = tmp_path / "train.png"
    test_file = tmp_path / "test.png"
    train_file.write_bytes(b"same image bytes")
    test_file.write_bytes(train_file.read_bytes())
    result = audit_split_content([{"name": "train", "frames": [str(train_file)]}],
                                 [{"name": "test", "frames": [str(test_file)]}])
    assert len(result["exact_duplicates"]) == 1
    test_file.write_bytes(b"same size, diff!")
    assert not audit_split_content([{"name": "train", "frames": [str(train_file)]}],
                                   [{"name": "test", "frames": [str(test_file)]}])["exact_duplicates"]


def test_manifest_rejects_ambiguous_sensor_metadata(tmp_path):
    path = _manifest(tmp_path, "train")
    rows = json.loads(path.read_text())
    rows[0]["layout"] = "mosaic"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="mosaic geometry"):
        read_manifest(path)
    rows[0]["layout"] = "HWC"
    rows[0]["visible"] = ["yes", "yes", "yes"]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="boolean list"):
        read_manifest(path)


def test_dassp_mosaic_normalization_is_explicit_and_fingerprinted(tmp_path):
    from PIL import Image

    raw = np.arange(64, dtype=np.uint16).reshape(8, 8) * 3
    image = tmp_path / "mosaic.tif"
    Image.fromarray(raw).save(image)
    row = {"layout": "mosaic", "mosaic_size": 4, "mosaic_order": list(range(15)),
           "bands": 15, "divisor": 1, "normalization": "frame_band_minmax_uint8"}
    cube = read_cube(image, row)
    # DaSSP X2Cube promotes uint16 arithmetic to float64 via the 1e-6 term.
    band = raw[0::4, 0::4]
    expected = ((band - band.min()) / (band.max() - band.min() + 1e-6) * 255).astype(np.uint8).astype(np.float32) / 255.
    np.testing.assert_array_equal(cube[..., 0], expected)
    assert cube.shape == (2, 2, 15)
    with pytest.raises(ValueError, match=r"outside \[0,1\]"):
        read_cube(image, {**row, "normalization": "divisor"})

    manifest = _manifest(tmp_path, "train")
    raw_rows = json.loads(manifest.read_text())
    original = split_fingerprint(read_manifest(manifest))
    raw_rows[0]["normalization"] = "frame_band_minmax_uint8"
    manifest.write_text(json.dumps(raw_rows))
    assert split_fingerprint(read_manifest(manifest)) != original


def test_separate_false_color_frames_are_aligned_and_split_checked(tmp_path):
    from PIL import Image

    hsi = tmp_path / "frame.npy"
    rgb = tmp_path / "frame.jpg"
    np.save(hsi, np.full((8, 10, 16), 100, np.uint8))
    Image.fromarray(np.full((8, 10, 3), 64, np.uint8)).save(rgb)
    row = {"name": "VIS_pair", "domain": "VIS", "bands": 16,
           "layout": "HWC", "divisor": 255, "rgb_indices": [0, 7, 15],
           "frames": [str(hsi)], "rgb_frames": [str(rgb)],
           "boxes": [[1, 1, 3, 3]]}
    path = tmp_path / "pair.json"
    path.write_text(json.dumps([row]))
    loaded = read_manifest(path)
    cube = read_cube(hsi, loaded[0])
    assert cube.shape == (8, 10, 19)
    np.testing.assert_allclose(cube[0, 0, :3], [64 / 255] * 3)
    np.testing.assert_allclose(cube[0, 0, 3:], [100 / 255] * 16)
    assert split_fingerprint(loaded) != split_fingerprint(read_manifest(_manifest(tmp_path, "other")))
    other_hsi = tmp_path / "other.npy"
    np.save(other_hsi, np.full((8, 10, 16), 100, np.uint8))
    other_row = {**row, "name": "VIS_other", "frames": [str(other_hsi)]}
    other_path = tmp_path / "other_pair.json"
    other_path.write_text(json.dumps([other_row]))
    with pytest.raises(ValueError, match="frame path overlap"):
        validate_disjoint(loaded, read_manifest(other_path))
    bad_rgb = tmp_path / "bad.png"
    Image.fromarray(np.zeros((7, 10, 3), np.uint8)).save(bad_rgb)
    row["rgb_frames"] = [str(bad_rgb)]
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="RGB/HSI spatial or channel mismatch"):
        read_cube(hsi, read_manifest(path)[0])


def test_hot_tab_groundtruth_and_sequence_names(tmp_path):
    gt = tmp_path / "groundtruth_rect.txt"
    gt.write_text("0\t104\t263\t151\t\n1\t105\t270\t149\t\n")
    np.testing.assert_array_equal(load_boxes(gt, "tab"), [[0, 104, 263, 151], [1, 105, 270, 149]])
    assert safe_name("VIS", "ball&mirror7").startswith("VIS_ball_mirror7_")


def test_checkpoint_restores_python_numpy_and_torch_rng(tmp_path):
    random.seed(71)
    np.random.seed(71)
    torch.manual_seed(71)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    state = gather_rng(DistributedContext(), torch.device("cpu"))
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, optimizer, None, {"test": True}, 0, "train", rng_by_rank=state)
    expected = (random.random(), np.random.random(), torch.rand(1).item())
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    resume_checkpoint(path, model, optimizer, None, {"test": True}, torch.device("cpu"), "train", None)
    actual = (random.random(), np.random.random(), torch.rand(1).item())
    assert actual == expected


def test_step_scheduler_and_optimizer_resume_exactly(tmp_path):
    cfg = read_cfg("configs/smoke.yaml")
    cfg["train"]["scheduler"] = {"type": "step", "step_size": 1, "gamma": 0.5}
    cfg["train"]["lr_multipliers"] = {"weight": 0.25}
    # The optimizer groups by top-level parameter prefix, so use a module
    # with one named group to verify both the multiplier and saved LR.
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.tensor(1.0)))
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    assert optimizer.param_groups[0]["lr"] == cfg["train"]["lr"] * 0.25
    model.weight.square().backward()
    optimizer.step()
    scheduler.step()
    saved_weight = model.weight.detach().clone()
    saved_lr = optimizer.param_groups[0]["lr"]
    path = tmp_path / "resume.pt"
    save_checkpoint(path, model, optimizer, scheduler, cfg, 0, "train_hash", "val_hash")
    model.weight.data.fill_(9)
    optimizer.param_groups[0]["lr"] = 9
    start, _ = resume_checkpoint(path, model, optimizer, scheduler, cfg, torch.device("cpu"),
                                 "train_hash", "val_hash")
    assert start == 1
    torch.testing.assert_close(model.weight, saved_weight)
    assert optimizer.param_groups[0]["lr"] == saved_lr
    assert scheduler.last_epoch == 1
    with pytest.raises(ValueError, match="manifest"):
        resume_checkpoint(path, model, optimizer, scheduler, cfg, torch.device("cpu"),
                          "train_hash", None)


def test_light_adapter_checkpoint_contains_only_trainable_weights(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    model[0].requires_grad_(False)
    path = tmp_path / "adapter.pt"
    save_adapter_checkpoint(path, model, {"experiment": "smoke"}, 3, "train_hash")
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["format"] == "qhst_adapter_v1"
    assert set(state["trainable_state"]) == {"1.weight", "1.bias"}
    assert "optimizer" not in state


def test_train_validate_and_test_use_same_online_path(tmp_path):
    train_path = _manifest(tmp_path, "train")
    val_path = _manifest(tmp_path, "val")
    cfg = read_cfg("configs/smoke.yaml")
    cfg["model"]["domains"] = {"VIS": 16}
    cfg["data"].update(samples_per_epoch=2, num_search=1, max_interval=2)
    cfg["train"].update(epochs=1, accum=1, workers=0, save_epochs=[1])
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    output = tmp_path / "output"
    train_main(["--config", str(config_path), "--manifest", str(train_path),
                "--val-manifest", str(val_path), "--out", str(output), "--device", "cpu"])
    assert (output / "latest.pt").is_file()
    assert (output / "epoch_0001.pt").is_file()
    assert (output / "final.pt").is_file()
    assert (output / "best.pt").is_file()
    validation = json.loads((output / "validation" / "epoch_0001.json").read_text())
    result = evaluate(cfg, val_path, output / "best.pt", tmp_path / "results", torch.device("cpu"))
    assert validation["manifest_sha256"] == result["manifest_sha256"]
    assert validation["overall"]["auc"] == result["overall"]["auc"]
    assert "qhst_ope_v1" in result["protocol"]
    cli_result = run_test_cli(["--config", str(config_path), "--manifest", str(val_path),
                            "--checkpoint", str(output / "best.pt"),
                            "--out", str(tmp_path / "cli_results"), "--device", "cpu"])
    for metric in ("auc", "dp20"):
        assert cli_result["overall"][metric] == result["overall"][metric]
    assert load_summary(tmp_path / "cli_results")["manifest_sha256"] == result["manifest_sha256"]
    history_before = (output / "history.jsonl").read_text()
    train(cfg, train_path, output, torch.device("cpu"), resume=output / "latest.pt", val_manifest=val_path)
    assert (output / "history.jsonl").read_text() == history_before


def test_hot_policy_rejects_official_test_as_train_validation(tmp_path):
    train_path = _manifest(tmp_path, "train")
    test_path = _manifest(tmp_path, "test")
    cfg = read_cfg("configs/smoke.yaml")
    cfg["train"]["validation_policy"] = "none"
    with pytest.raises(ValueError, match="forbids validation"):
        train(cfg, train_path, tmp_path / "run", torch.device("cpu"), val_manifest=test_path)


def test_hot_protocol_roles_block_test_split_training(tmp_path):
    test_path = _manifest(tmp_path, "official_test")
    rows = json.loads(test_path.read_text())
    rows[0]["source_split"] = "test"
    test_path.write_text(json.dumps(rows))
    cfg = read_cfg("configs/hot2023_pilot.yaml")
    with pytest.raises(ValueError, match="source_split=train"):
        train(cfg, test_path, tmp_path / "run", torch.device("cpu"))


def test_two_epoch_batch_resume_keeps_full_config_and_partial_batch(tmp_path):
    manifest = _manifest(tmp_path, "train")
    cfg = read_cfg("configs/smoke.yaml")
    cfg["model"]["domains"] = {"VIS": 16}
    cfg["data"].update(samples_per_epoch=3, num_search=1, max_interval=2)
    cfg["train"].update(epochs=2, batch_size=2, accum=2, workers=0,
                        validation_policy="none", save_epochs=[1])
    output = tmp_path / "run"
    train(cfg, manifest, output, torch.device("cpu"), stop_after_epoch=1)
    first = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
    assert first["epoch"] == 0 and first["config"]["train"]["epochs"] == 2
    assert len((output / "history.jsonl").read_text().splitlines()) == 1
    train(cfg, manifest, output, torch.device("cpu"), resume=output / "latest.pt")
    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    assert [row["samples"] for row in history] == [3, 3]
    assert [row["epoch"] for row in history] == [1, 2]
    assert (output / "final.pt").is_file()


def test_conventional_interfaces_and_direct_scripts():
    assert LibTrackerNet is TrackerNet
    assert LibOnlineTracker is OnlineTracker
    assert LibSparseHOT is SparseHOT
    root = Path(__file__).resolve().parents[1]
    for script in ("train.py", "test.py"):
        completed = subprocess.run([sys.executable, str(root / "tracking" / script), "--help"],
                                   cwd=root, capture_output=True, text=True, check=True)
        assert "--manifest" in completed.stdout


