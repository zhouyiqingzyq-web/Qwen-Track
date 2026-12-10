"""Sparse, ordered HOT training snippets with domain homogeneous batches."""

import numpy as np
import torch
from torch.utils.data import Dataset

from qhst.protocols import crop, read_cube


class SparseHOT(Dataset):
    def __init__(self, rows, cfg, seed=0):
        self.rows = rows
        self.cfg = cfg
        self.seed = seed
        self.epoch = 0
        self.valid = []
        count, interval = cfg["num_search"], cfg["max_interval"]
        for row in rows:
            visible = np.flatnonzero(row["visible"])
            anchors = [(int(index), visible[(visible > index) & (visible <= index + interval)]) for index in visible]
            self.valid.append([(index, choices) for index, choices in anchors if len(choices) >= count])
        self.eligible = [index for index, choices in enumerate(self.valid) if choices]
        if not self.eligible:
            raise ValueError("No sequence has enough ordered visible frames in max_interval")

    def __len__(self):
        return self.cfg["samples_per_epoch"]

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        cfg = self.cfg
        for _ in range(20):
            row_index = int(rng.choice(self.eligible))
            row = self.rows[row_index]
            choices = self.valid[row_index]
            template_index, available = choices[int(rng.integers(len(choices)))]
            search_indices = np.sort(rng.choice(available, cfg["num_search"], replace=False))
            template, _, _ = crop(read_cube(row["frames"][template_index], row), row["boxes"][template_index],
                                  cfg["template_size"], cfg["template_factor"])
            searches, boxes = [], []
            for frame_index in search_indices:
                box = row["boxes"][frame_index]
                image = read_cube(row["frames"][frame_index], row)
                for _ in range(10):
                    search, _, label = crop(image, box, cfg["search_size"], cfg["search_factor"], box,
                                            rng, cfg["center_jitter"], cfg["scale_jitter"])
                    center = label[:2] + label[2:] / 2
                    if (center >= 0).all() and (center < 1).all():
                        break
                else:
                    break
                searches.append(search)
                boxes.append(label)
            if len(searches) == len(search_indices):
                return {
                    "template": template, "search": torch.stack(searches),
                    "boxes": torch.tensor(np.stack(boxes)), "domain": row["domain"],
                    "rgb_indices": row["rgb_indices"],
                }
        raise RuntimeError("Could not generate valid training crops")


def homogeneous_collate(batch):
    keys = {(item["domain"], tuple(item["rgb_indices"]), item["template"].shape[0]) for item in batch}
    if len(keys) != 1:
        raise ValueError("Use batch_size=1 or homogeneous domain batches")
    result = {key: torch.stack([item[key] for item in batch]) for key in ("template", "search", "boxes")}
    result.update(domain=batch[0]["domain"], rgb_indices=batch[0]["rgb_indices"])
    return result
