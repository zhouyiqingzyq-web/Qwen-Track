import torch
from torch.nn import functional as F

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

def tracking_loss(out,gt):
    p=out['score'].float().clamp(1e-5,1-1e-5); b,_,h,w=p.shape; gt=gt.float()
    ctr=gt[:,:2]+gt[:,2:]/2; grid=ctr*torch.tensor([w,h],device=p.device); ix=grid[:,0].floor().long().clamp(0,w-1); iy=grid[:,1].floor().long().clamp(0,h-1); idx=iy*w+ix
    yy,xx=torch.meshgrid(torch.arange(h,device=p.device),torch.arange(w,device=p.device),indexing='ij'); target=torch.exp(-((xx[None]-ix[:,None,None])**2+(yy[None]-iy[:,None,None])**2)/2)[:,None]; pos=target.eq(1)
    focal=-(torch.log(p)*(1-p)**2*pos+torch.log1p(-p)*p**2*(1-target)**4*(~pos)).sum()/b
    pred=box_at(out,idx); return focal+5*F.l1_loss(pred,gt)+2*(1-giou(pred,gt)).mean()
