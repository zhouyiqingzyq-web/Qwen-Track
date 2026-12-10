"""Online tracker state and crop/inference loop; never reads a current-frame GT box."""

import numpy as np
import torch

from qhst.loss import decode
from qhst.protocols import clip_box, crop, map_back


class OnlineTracker:
    def __init__(self, net, cfg, device):
        self.net = net.eval()
        self.cfg = cfg
        self.device = device
        self.box = None
        self.p = None
        self.cache = None

    @torch.no_grad()
    def initialize(self, image, box, row):
        self.row = row
        self.box = np.asarray(box, np.float32).copy()
        self.p = None
        data = self.cfg["data"]
        self.z = crop(image, box, data["template_size"], data["template_factor"])[0][None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.cfg["train"].get("amp", True)):
            self.cache = (self.net.encode_view(self.z, row["domain"], row["rgb_indices"])
                          if self.net.use_vision and (self.net.use_context or self.net.propagate) else None)
        return self.box.copy()

    @torch.no_grad()
    def track(self, image):
        if self.box is None:
            raise RuntimeError("Call initialize before track")
        data = self.cfg["data"]
        search, meta, _ = crop(image, self.box, data["search_size"], data["search_factor"])
        search = search[None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.cfg["train"].get("amp", True)):
            output = self.net(self.z, search, self.row["domain"], self.row["rgb_indices"], self.p, self.cache)
        box = decode(output, window=self.cfg.get("test", {}).get("hann", True))[0].cpu().numpy()
        if not np.isfinite(box).all() or (box[2:] <= 0).any():
            raise FloatingPointError("Invalid prediction")
        self.box = clip_box(map_back(box, meta), *image.shape[:2])
        self.p = output["implicit"]
        return self.box.copy()
