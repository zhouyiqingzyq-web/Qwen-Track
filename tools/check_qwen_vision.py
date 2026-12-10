"""Check real Qwen Vision intermediate, merger and DeepStack token layout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qhst.foundation import QwenFoundation, pack_patches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/Qwen3-VL-2B-Instruct"))
    args = parser.parse_args()
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

    torch.manual_seed(17)
    raw = np.random.default_rng(17).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    image = torch.from_numpy(raw.copy()).permute(2, 0, 1)[None].float() / 255
    processor = Qwen2VLImageProcessorFast.from_pretrained(args.weights, local_files_only=True)
    official = processor(images=Image.fromarray(raw), return_tensors="pt", do_resize=False)
    foundation = QwenFoundation({"weights": str(args.weights), "checkpoint": False}, context_enabled=False)
    foundation.eval()
    patches, grid = pack_patches((image - foundation.mean) / foundation.std)
    torch.testing.assert_close(patches, official["pixel_values"].float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grid, official["image_grid_thw"])

    captured = {}
    handles = [foundation.vision.blocks[index].register_forward_hook(
        lambda _module, _inputs, output, index=index: captured.setdefault(index, []).append(output.detach().clone()))
        for index in foundation.indices]
    try:
        with torch.no_grad():
            merged, deepstack = foundation.vision(official["pixel_values"].float(), grid_thw=official["image_grid_thw"])
            levels, own_merged, own_deepstack = foundation.encode(image)
    finally:
        for handle in handles:
            handle.remove()
    gh, gw = image.shape[-2] // 16, image.shape[-1] // 16
    raster = torch.arange(gh * gw).reshape(gh, gw)
    block_to_raster = raster.reshape(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    errors = []
    for level, index in zip(levels, foundation.indices):
        if len(captured[index]) != 2:
            raise AssertionError(f"Expected two Vision hook calls at layer {index}")
        torch.testing.assert_close(captured[index][0], captured[index][1], atol=1e-5, rtol=1e-5)
        expected = torch.empty_like(level)
        expected[:, block_to_raster] = captured[index][0].reshape(1, gh * gw, -1)
        errors.append((level - expected).abs().max().item())
        torch.testing.assert_close(level, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(own_merged, merged.reshape(1, -1, foundation.ddim), atol=1e-5, rtol=1e-5)
    for own, native in zip(own_deepstack, deepstack):
        torch.testing.assert_close(own, native.reshape(1, -1, foundation.ddim), atol=1e-5, rtol=1e-5)
    print(f"Qwen Vision layout passed: grid={grid.tolist()}, levels={foundation.indices}, "
          f"level_max_abs={errors}, merger={tuple(own_merged.shape)}, deepstack={len(own_deepstack)}")


if __name__ == "__main__":
    main()
