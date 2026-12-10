"""Sparse, ordered HOT training snippets with domain homogeneous batches."""

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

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
        self.eligible_by_domain = {}
        for index in self.eligible:
            row = self.rows[index]
            key = (row["domain"], tuple(row["rgb_indices"]), row["bands"], row["layout"])
            self.eligible_by_domain.setdefault(key, []).append(index)

    def __len__(self):
        return self.cfg["samples_per_epoch"]

    def domain_key(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        row = self.rows[int(rng.choice(self.eligible))]
        return (row["domain"], tuple(row["rgb_indices"]), row["bands"], row["layout"])

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        cfg = self.cfg
        first_row = int(rng.choice(self.eligible))
        row0 = self.rows[first_row]
        domain_key = (row0["domain"], tuple(row0["rgb_indices"]), row0["bands"], row0["layout"])
        for attempt in range(20):
            row_index = first_row if attempt == 0 else int(rng.choice(self.eligible_by_domain[domain_key]))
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


class DomainBatchSampler(Sampler):
    """Group the existing IID sequence draws without changing their domain counts."""

    def __init__(self, dataset, batch_size, seed=0, rank=0, world_size=1):
        if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid batch or distributed sampler arguments")
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self.rank, self.world_size = rank, world_size

    def __iter__(self):
        groups = {key: [] for key in self.dataset.eligible_by_domain}
        for index in range(len(self.dataset)):
            groups[self.dataset.domain_key(index)].append(index)
        batches = [indices[start:start + self.batch_size]
                   for indices in groups.values()
                   for start in range(0, len(indices), self.batch_size)]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.dataset.epoch, 117]))
        rng.shuffle(batches)
        # Shard full batches; every sample belongs to exactly one rank.
        yield from batches[self.rank::self.world_size]

    def __len__(self):
        counts = {key: 0 for key in self.dataset.eligible_by_domain}
        for index in range(len(self.dataset)):
            counts[self.dataset.domain_key(index)] += 1
        total = sum((count + self.batch_size - 1) // self.batch_size for count in counts.values())
        return len(range(self.rank, total, self.world_size))


def homogeneous_collate(batch):
    keys = {(item["domain"], tuple(item["rgb_indices"]), item["template"].shape[0]) for item in batch}
    if len(keys) != 1:
        raise ValueError("Batch contains incompatible spectral domains or layouts")
    result = {key: torch.stack([item[key] for item in batch]) for key in ("template", "search", "boxes")}
    result.update(domain=batch[0]["domain"], rgb_indices=batch[0]["rgb_indices"])
    return result
