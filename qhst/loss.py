import torch
from torch.nn import functional as F
from lib.utils.heapmap_utils import generate_heatmap
from lib.utils.focal_loss import FocalLoss

def decode(out,window=False):
    score=out['score'].float(); b,_,h,w=score.shape
    if window:
        wy=torch.hann_window(h,periodic=False,device=score.device); wx=torch.hann_window(w,periodic=False,device=score.device)
        score=score*(wy[:,None]*wx[None,:])
    idx=score.flatten(1).argmax(1); return box_at(out,idx)

def box_at(out,idx):
    b,_,h,w=out['score'].shape; i=idx[:,None,None].expand(-1,2,1)
    s=out['size'].float().flatten(2).gather(2,i).squeeze(-1).clamp_min(1e-4)
    o=out['offset'].float().flatten(2).gather(2,i).squeeze(-1)
    center=(torch.stack([idx%w,idx//w],1).float()+o)/torch.tensor([w,h],device=s.device)
    return torch.cat([center-s/2,s],1)

def giou(a,b):
    a2=a[:,:2]+a[:,2:]; b2=b[:,:2]+b[:,2:]; lt=torch.maximum(a[:,:2],b[:,:2]); rb=torch.minimum(a2,b2)
    inter=(rb-lt).clamp_min(0).prod(1); union=a[:,2:].prod(1)+b[:,2:].prod(1)-inter
    enc=(torch.maximum(a2,b2)-torch.minimum(a[:,:2],b[:,:2])).clamp_min(0).prod(1)
    return inter/union.clamp_min(1e-6)-(enc-union)/enc.clamp_min(1e-6)


def box_iou_xywh(a, b):
    """Per-sample IoU for normalized xywh boxes; never a GIoU surrogate."""
    a2 = a[:, :2] + a[:, 2:]
    b2 = b[:, :2] + b[:, 2:]
    overlap = (torch.minimum(a2, b2) - torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(1)
    union = a[:, 2:].prod(1) + b[:, 2:].prod(1) - overlap
    return overlap / union.clamp_min(1e-6)

def tracking_loss(out,gt):
    parts = tracking_loss_parts(out, gt)
    return parts['total']


def tracking_loss_parts(out,gt):
    """DaSSP/OSTrack CENTER supervision for normalized xywh ground truth."""
    score=out['score'].float()
    if score.ndim!=4 or score.shape[1]!=1 or score.shape[-1]!=score.shape[-2]:
        raise ValueError('CENTER score must have shape [B,1,H,H]')
    if gt.shape!=(score.shape[0],4):
        raise ValueError('Ground truth must have shape [B,4]')
    gt=gt.to(device=score.device,dtype=torch.float32)
    if not torch.isfinite(gt).all() or (gt[:,2:]<=0).any():
        raise ValueError('Ground truth boxes must be finite with positive width and height')
    # Upstream generate_heatmap uses target width/height and a rounded center.
    grid=score.shape[-1]
    target=generate_heatmap(gt.unsqueeze(0),patch_size=grid*16,stride=16)[0].unsqueeze(1)
    focal=FocalLoss()(score.clamp(1e-6,1-1e-6),target)
    if 'pred_boxes' in out:
        pred_c=out['pred_boxes'].float()
        if pred_c.shape!=(score.shape[0],1,4):
            raise ValueError('CENTER pred_boxes must have shape [B,1,4]')
        pred_c=pred_c[:,0]
        pred=torch.cat((pred_c[:,:2]-pred_c[:,2:]/2,pred_c[:,2:]),1)
    else:
        # Smoke head uses the same score-argmax rule as the original head.
        pred=decode(out)
    if not torch.isfinite(pred).all() or (pred[:,2:]<=0).any():
        raise ValueError('Predicted boxes must be finite with positive width and height')
    pred_xyxy=torch.cat((pred[:,:2],pred[:,:2]+pred[:,2:]),1)
    gt_xyxy=torch.cat((gt[:,:2],gt[:,:2]+gt[:,2:]),1).clamp(0,1)
    l1=F.l1_loss(pred_xyxy,gt_xyxy)
    giou_loss=(1-giou(pred,torch.cat((gt_xyxy[:,:2],gt_xyxy[:,2:]-gt_xyxy[:,:2]),1))).mean()
    return {'focal': focal, 'l1': l1, 'giou': giou_loss,
            'iou': box_iou_xywh(pred.detach(), gt.detach()).mean(),
            'total': focal+5*l1+2*giou_loss}
