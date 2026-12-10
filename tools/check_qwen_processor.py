"""Compare QwenHSTrack patch packing with the pinned Qwen3-VL image processor."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qhst.foundation import pack_patches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="weights/Qwen3-VL-2B-Instruct")
    args = parser.parse_args(argv)

    import transformers
    if transformers.__version__ != "4.57.3":
        raise RuntimeError("This contract is pinned to transformers==4.57.3")
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

    root = Path(args.weights)
    processor = Qwen2VLImageProcessorFast.from_pretrained(root, local_files_only=True)
    if (processor.patch_size, processor.temporal_patch_size, processor.merge_size) != (16, 2, 2):
        raise ValueError("Unexpected Qwen3-VL vision patch geometry")
    raw = np.random.default_rng(17).integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    official = processor(images=Image.fromarray(raw), return_tensors="pt", do_resize=False)
    image = torch.from_numpy(raw.copy()).permute(2, 0, 1)[None].float() / 255.
    mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
    packed, grid = pack_patches((image - mean) / std)
    torch.testing.assert_close(grid, official["image_grid_thw"])
    torch.testing.assert_close(packed, official["pixel_values"].float(), atol=1e-5, rtol=1e-5)
    print(f"Qwen patch contract passed: grid={grid.tolist()}, patches={tuple(packed.shape)}")


if __name__ == "__main__":
    main()
