"""Optional torchrun process setup and dataset sharding."""

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    world_size: int = 1

    @property
    def enabled(self):
        return self.world_size > 1

    @property
    def primary(self):
        return self.rank == 0


def setup(device):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext(), device
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return DistributedContext(rank, world_size), device


def sampler(dataset, context, seed):
    if not context.enabled:
        return None
    return DistributedSampler(dataset, num_replicas=context.world_size, rank=context.rank,
                              shuffle=False, drop_last=False, seed=seed)


def global_mean(local_sum, local_count, device, context):
    values = torch.tensor([local_sum, local_count], device=device, dtype=torch.float64)
    if context.enabled:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return float(values[0] / values[1])


def gather_rng(context, device):
    numpy_state = np.random.get_state()
    local = {"torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
             "python": random.getstate(),
             "numpy": (numpy_state[0], torch.from_numpy(numpy_state[1].astype(np.int64)),
                       numpy_state[2], numpy_state[3], numpy_state[4])}
    if not context.enabled:
        return [local]
    gathered = [None] * context.world_size
    dist.all_gather_object(gathered, local)
    return gathered


def barrier(context):
    if context.enabled:
        dist.barrier()


def cleanup(context):
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()
