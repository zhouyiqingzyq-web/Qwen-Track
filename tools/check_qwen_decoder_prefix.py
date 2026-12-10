"""Numerically compare a truncated Qwen decoder with the next native layer input."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

from qhst.foundation import load_prefix, spatial_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--layers", type=int, default=6)
    args = parser.parse_args()
    import transformers
    if transformers.__version__ != "4.57.3":
        raise RuntimeError("This check requires transformers==4.57.3")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    config = Qwen3VLConfig.from_dict(json.loads((args.weights / "config.json").read_text())).text_config
    if not 4 <= args.layers < config.num_hidden_layers:
        parser.error("--layers must preserve three DeepStack injections and leave a next layer")

    def build(depth, truncate):
        local = copy.deepcopy(config)
        local.num_hidden_layers = depth
        local.vocab_size = 1
        local.pad_token_id = None
        local.use_cache = False
        local._attn_implementation = "sdpa"
        model = Qwen3VLTextModel(local)
        model.embed_tokens = nn.Identity()
        if truncate:
            model.norm = nn.Identity()
        load_prefix(model, args.weights, "model.language_model.")
        return model.eval()

    torch.manual_seed(17)
    short = build(args.layers, True)
    extended = build(args.layers + 1, False)
    dim = config.hidden_size
    # z 2x2, history 2, x 2x2, query 2. Visual positions occur only in z/x.
    inputs = torch.randn(1, 12, dim) * .01
    position_ids = spatial_positions(1, 2, 2, 2, 2, 2, inputs.device)
    visual_mask = torch.zeros(1, 12, dtype=torch.bool)
    visual_mask[:, :4] = True
    visual_mask[:, 6:10] = True
    deepstack = [torch.randn(8, dim) * .01 for _ in range(3)]
    captured = []
    handle = extended.layers[args.layers - 1].register_forward_hook(
        lambda _module, _inputs, output: captured.append(output.detach().clone()))
    kwargs = dict(inputs_embeds=inputs, position_ids=position_ids,
                  visual_pos_masks=visual_mask, deepstack_visual_embeds=deepstack,
                  use_cache=False, return_dict=True)
    try:
        with torch.no_grad():
            short_output = short(**kwargs).last_hidden_state
            extended(**kwargs)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise AssertionError(f"Expected one native layer hook, got {len(captured)}")
    # Layer 6 is past the three native DeepStack injections (at layers 0/1/2).
    difference = (short_output - captured[0]).abs()
    print(f"Qwen decoder prefix layers={args.layers} shape={tuple(short_output.shape)} "
          f"max_abs={difference.max().item():.9g} mean_abs={difference.mean().item():.9g}")
    torch.testing.assert_close(short_output, captured[0], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    main()
