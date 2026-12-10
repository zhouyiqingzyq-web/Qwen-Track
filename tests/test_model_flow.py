"""Contracts behind the current method and gradient-flow diagrams."""

import copy

import pytest
import torch
import yaml

from qhst.config import read_cfg
from qhst.model import TrackerNet, down
from qhst.training.actor import backward_snippet


def test_vision_only_skips_unused_template_qwen_path():
    cfg = read_cfg("configs/smoke.yaml")
    cfg["model"].update(vision=True, context=False, propagate=False)
    model = TrackerNet(cfg).eval()
    calls = []
    original = model.encode_view
    def record(x, domain, indices):
        calls.append(x.shape[-1])
        return original(x, domain, indices)
    model.encode_view = record
    with torch.no_grad():
        model(torch.rand(1, 16, 64, 64), torch.rand(1, 16, 96, 96), "VIS", [0, 7, 15])
    assert calls == [96]

    cfg["model"].update(context=True, propagate=True)
    full = TrackerNet(cfg).eval()
    calls.clear()
    original = full.encode_view
    def record_full(x, domain, indices):
        calls.append(x.shape[-1])
        return original(x, domain, indices)
    full.encode_view = record_full
    with torch.no_grad():
        full(torch.rand(1, 16, 64, 64), torch.rand(1, 16, 96, 96), "VIS", [0, 7, 15])
    assert calls == [64, 96]


def test_condition_source_configuration_is_restricted(tmp_path):
    cfg = read_cfg("configs/smoke.yaml")
    cfg["model"]["spectral_condition_source"] = "unknown"
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="spectral_condition_source"):
        read_cfg(path)


def test_native_condition_uses_pre_fusion_features():
    cfg = read_cfg("configs/smoke.yaml")
    cfg["model"]["spectral_condition_source"] = "native"
    torch.manual_seed(17)
    model = TrackerNet(cfg).eval()
    template = torch.rand(1, 16, 64, 64)
    search = torch.rand(1, 16, 96, 96)
    selected = [0, 7, 15]
    captured = []
    hook = model.condition.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
    with torch.no_grad():
        model(template, search, "VIS", selected)
        native_template, native_search = model.native(template, search, selected, "VIS",
                                                       (template[:, selected], search[:, selected]))
    hook.remove()
    torch.testing.assert_close(captured[0], down(native_template, 4))
    torch.testing.assert_close(captured[1], down(native_search, 6))

    fused_cfg = copy.deepcopy(cfg)
    fused_cfg["model"]["spectral_condition_source"] = "fused"
    torch.manual_seed(17)
    fused_model = TrackerNet(fused_cfg).eval()
    fused_inputs = []
    hook = fused_model.condition.register_forward_pre_hook(
        lambda module, inputs: fused_inputs.append(inputs[0].detach().clone()))
    with torch.no_grad():
        fused_model(template, search, "VIS", selected)
    hook.remove()
    assert not torch.allclose(captured[0], fused_inputs[0])


def test_actor_stops_gradient_at_frame_boundary(monkeypatch):
    from qhst.training import actor

    class TwoFrame(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor(1.))
            self.second = torch.nn.Parameter(torch.tensor(2.))
            self.calls = 0

        def forward(self, template, search, domain, rgb_indices, previous):
            self.calls += 1
            if self.calls == 1:
                return {"value": self.first, "implicit": self.first.reshape(1, 1, 1)}
            assert previous is not None and not previous.requires_grad
            return {"value": self.second + previous.sum(), "implicit": None}

    monkeypatch.setattr(actor, "tracking_loss", lambda prediction, boxes: prediction["value"])
    model = TwoFrame()
    batch = {"template": torch.zeros(1, 1, 32, 32),
             "search": torch.zeros(1, 2, 1, 32, 32),
             "boxes": torch.zeros(1, 2, 4), "domain": "VIS", "rgb_indices": [0, 0, 0]}
    backward_snippet(model, batch, torch.device("cpu"), {"train": {"amp": False}}, 1, 0, 0)
    torch.testing.assert_close(model.first.grad, torch.tensor(.5))
    torch.testing.assert_close(model.second.grad, torch.tensor(.5))
