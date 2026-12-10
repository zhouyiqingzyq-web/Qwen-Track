"""Tool contracts: reproducible manifests, safe generation, and fair comparisons."""

import json
from pathlib import Path

import pytest

from tools.analyze_results import compare
from tools.build_manifest import load_boxes, main as build_manifest
from tools.check_data import main as check_data
from tools.make_ablations import main as make_ablations
from tools.make_demo import main as make_demo
from tools.merge_manifests import main as merge_manifests
from tools.visualize_data import main as visualize_data


ROOT = Path(__file__).resolve().parents[1]


def test_demo_data_audit_and_overwrite_guard(tmp_path):
    demo = tmp_path / "demo"
    make_demo(["--out", str(demo)])
    with pytest.raises(FileExistsError):
        make_demo(["--out", str(demo)])
    report = check_data(["--config", str(ROOT / "configs/smoke.yaml"),
                         "--train", str(demo / "train.json"),
                         "--test", str(demo / "test.json"),
                         "--max-frames", "3", "--report", str(tmp_path / "audit.json")])
    assert report["train"]["frames"] == 30
    assert report["test"]["decoded_frames"] == 9
    assert json.loads((tmp_path / "audit.json").read_text())["train"]["sequences"] == 3
    with pytest.raises(ValueError, match="split overlap"):
        check_data(["--config", str(ROOT / "configs/smoke.yaml"),
                    "--train", str(demo / "train.json"), "--val", str(demo / "train.json")])
    damaged = json.loads((demo / "test.json").read_text())
    damaged[0]["visible"] = [True] * 10
    damaged[0]["boxes"][1] = [0, 0, 0, 0]
    (demo / "test.json").write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="visible=True has invalid GT"):
        check_data(["--config", str(ROOT / "configs/smoke.yaml"),
                    "--test", str(demo / "test.json")])
    make_demo(["--out", str(demo), "--force"])


def test_ablations_check_detects_stale_config(tmp_path):
    out = tmp_path / "ablations"
    make_ablations(["--out", str(out)])
    make_ablations(["--out", str(out), "--check"])
    target = out / "A5_full.yaml"
    target.write_text(target.read_text().replace("tokens: 4", "tokens: 3"))
    with pytest.raises(ValueError, match="stale"):
        make_ablations(["--out", str(out), "--check"])


def test_result_comparison_requires_matching_protocol_and_manifest(tmp_path):
    base = {"protocol": "qhst_ope_v1", "manifest_sha256": "abc",
            "overall": {"auc": .5, "dp20": .6, "fps": 10.},
            "domains": {"VIS": {"auc": .5, "dp20": .6, "fps": 10.}},
            "sequences": [{"name": "VIS_1"}]}
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text(json.dumps(base))
    second.write_text(json.dumps({**base, "overall": {**base["overall"], "auc": .7}}))
    assert compare([f"first={first}", f"second={second}"])["ranking_by_auc"] == ["second", "first"]
    second.write_text(json.dumps({**base, "manifest_sha256": "different"}))
    with pytest.raises(ValueError, match="fingerprint differs"):
        compare([f"first={first}", f"second={second}"])


def test_merge_and_visualize_domain_manifests(tmp_path):
    demo = tmp_path / "demo"
    make_demo(["--out", str(demo)])
    rows = json.loads((demo / "train.json").read_text())
    inputs = []
    for row in rows:
        path = demo / f"{row['domain'].lower()}.json"
        path.write_text(json.dumps([row]))
        inputs.append(str(path))
    merged = demo / "merged.json"
    merge_manifests([*inputs, "--config", str(ROOT / "configs/smoke.yaml"), "--out", str(merged)])
    assert len(json.loads(merged.read_text())) == 3
    assert Path(json.loads(merged.read_text())[0]["frames"][0]).is_absolute()
    rendered = visualize_data(["--manifest", str(merged), "--out", str(tmp_path / "preview"),
                               "--max-sequences", "1", "--frames-per-sequence", "2"])
    assert len(rendered) == 2 and all(Path(path).is_file() for path in rendered)


def test_imec25_manifest_floor_and_annotated_prefix(tmp_path):
    root = tmp_path / "hsi"
    rgb_root = tmp_path / "rgb"
    hsi_seq = root / "airplane"
    rgb_seq = rgb_root / "airplane"
    (hsi_seq / "imgs").mkdir(parents=True)
    (rgb_seq / "HSI-FalseColor").mkdir(parents=True)
    for index in range(1, 7):
        (hsi_seq / "imgs" / f"{index:04d}.tif").touch()
        (rgb_seq / "HSI-FalseColor" / f"{index:04d}.jpg").touch()
    (hsi_seq / "groundtruth_rect.txt").write_text("1276,375,256,100\n" * 5)
    out = tmp_path / "imec.json"
    args = ["--root", str(root), "--rgb-root", str(rgb_root), "--out", str(out),
            "--domain", "IMEC25", "--bands", "25", "--layout", "mosaic",
            "--mosaic-size", "5", "--mosaic-order", *map(str, range(25)),
            "--divisor", "255", "--normalization", "frame_band_minmax_uint8",
            "--rgb-indices", "0", "12", "24", "--frames", "imgs/*.tif",
            "--rgb-frames", "HSI-FalseColor/*.jpg", "--gt", "groundtruth_rect.txt",
            "--box-scale", "0.2", "--floor-box-after-scale"]
    with pytest.raises(ValueError, match="GT must be aligned"):
        build_manifest(args)
    build_manifest([*args, "--truncate-unlabelled-tail"])
    row = json.loads(out.read_text())[0]
    assert len(row["frames"]) == len(row["rgb_frames"]) == len(row["boxes"]) == 5
    assert row["boxes"][0] == [255., 75., 51., 20.]
    assert row["gt_transform"]["truncated_unlabelled_tail"] is True


def test_gt_trailing_blank_lines_match_imec_test_loader(tmp_path):
    gt = tmp_path / "groundtruth_rect.txt"
    gt.write_text("10,20,30,40\r\n11,21,30,40\r\n\r\n")
    assert load_boxes(gt, "comma").tolist() == [[10, 20, 30, 40], [11, 21, 30, 40]]
    gt.write_text("10,20,30,40\n\n11,21,30,40\n")
    with pytest.raises(ValueError, match="empty GT row"):
        load_boxes(gt, "comma")
    gt.write_text("10,20,30,40\n11\t21\t30\t40\n12 22 30 40\n")
    assert load_boxes(gt, "auto").tolist() == [
        [10, 20, 30, 40], [11, 21, 30, 40], [12, 22, 30, 40]]
