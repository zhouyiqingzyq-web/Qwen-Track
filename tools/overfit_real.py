"""Fixed real HOT snippet overfit diagnostic; never use official test frames."""

import argparse
import json
from pathlib import Path

import torch

from qhst.config import read_cfg
from qhst.data import SparseHOT, homogeneous_collate, read_manifest
from qhst.loss import decode, tracking_loss_parts
from qhst.training.optimizer import make_optimizer
from qhst.training.trainer import build


def box_metrics(pred, gt, pixels):
    a0, b0 = pred[:, :2], gt[:, :2]
    a1, b1 = a0 + pred[:, 2:], b0 + gt[:, 2:]
    inter = (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp_min(0).prod(1)
    union = pred[:, 2:].prod(1) + gt[:, 2:].prod(1) - inter
    iou = (inter / union.clamp_min(1e-6)).mean()
    center = ((a0 + pred[:, 2:] / 2) - (b0 + gt[:, 2:] / 2)).norm(dim=1).mean() * pixels
    return float(iou), float(center)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--domain', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if not 100 <= args.steps <= 300:
        parser.error('--steps must be between 100 and 300 optimizer updates')
    cfg = read_cfg(args.config)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; no GPU overfit result was produced')
    rows = [row for row in read_manifest(args.manifest) if row['domain'] == args.domain]
    if not rows:
        raise ValueError(f'No {args.domain} sequences in manifest')
    required = cfg['data'].get('required_train_split')
    if required is not None and any(row.get('source_split') != required for row in rows):
        raise ValueError('Overfit diagnostic accepts only official training sequences')
    torch.manual_seed(cfg['train']['seed'])
    batch = homogeneous_collate([SparseHOT(rows, cfg['data'], seed=cfg['train']['seed'])[0]])
    template = batch['template'].to(device)
    searches = batch['search'].to(device)
    boxes = batch['boxes'].to(device)
    model = build(cfg, device).train()
    optimizer = make_optimizer(model, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w') as stream:
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            previous = None
            records = []
            for index in range(searches.shape[1]):
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == 'cuda' and cfg['train']['amp']):
                    output = model(template, searches[:, index], args.domain,
                                   batch['rgb_indices'], previous)
                    parts = tracking_loss_parts(output, boxes[:, index])
                if not torch.isfinite(parts['total']):
                    raise FloatingPointError(f'Nonfinite loss at update {step}, search {index}')
                (parts['total'] / searches.shape[1]).backward()
                with torch.no_grad():
                    iou, error = box_metrics(decode(output), boxes[:, index], cfg['data']['search_size'])
                records.append({**{key: float(value.detach()) for key, value in parts.items()},
                                'iou': iou, 'center_error_px': error})
                previous = output['implicit'].detach() if output['implicit'] is not None else None
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                           cfg['train']['clip'], error_if_nonfinite=True)
            optimizer.step()
            report = {'step': step, 'domain': args.domain, 'frames': records}
            stream.write(json.dumps(report) + '\n')
            stream.flush()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(json.dumps(report), flush=True)
    if device.type == 'cuda':
        print('peak_allocated_bytes', torch.cuda.max_memory_allocated(device))


if __name__ == '__main__':
    main()
