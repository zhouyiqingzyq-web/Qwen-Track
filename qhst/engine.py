import json,random,time
from pathlib import Path
import numpy as np
import torch,yaml
from torch.utils.data import DataLoader
from .data import read_manifest,read_cube,crop,map_back,clip_box,SparseHOT,homogeneous_collate
from .model import TrackerNet
from .loss import tracking_loss,decode

def read_cfg(path):
    c=yaml.safe_load(Path(path).read_text()); d=c['data']; m=c['model']; t=c['train']
    if any(d[k]<32 or d[k]%32 for k in ('template_size','search_size')): raise ValueError('Crop sizes divisible by 32')
    if d['num_search']<1 or d['max_interval']<d['num_search'] or t['batch_size']!=1 or t['accum']<1 or m['tokens']<1: raise ValueError('Invalid config; use batch_size=1 for heterogeneous domain sampling')
    return c

def seed_all(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def build(c,device):
    net=TrackerNet(c).to(device)
    # Optional frozen BF16 weights; keep trainable params in FP32.
    if device.type=='cuda' and c['train'].get('amp',True):
        if not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 not supported; disable amp')
        if net.use_vision:
            if net.mode=='official' and net.foundation.train_decoder: net.foundation.vision.to(dtype=torch.bfloat16)
            else: net.foundation.to(dtype=torch.bfloat16)
    return net

def check_rows(rows,c):
    for r in rows:
        if c['model']['domains'].get(r['domain'])!=r['bands']: raise ValueError(f"Domain mismatch: {r['name']}")

def train(c,manifest,out,device,resume=None):
    seed_all(c['train']['seed']); rows=read_manifest(manifest); check_rows(rows,c); ds=SparseHOT(rows,c['data'],c['train']['seed']); tr=c['train']; model=build(c,device); model.train()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=tr['lr'],weight_decay=tr['weight_decay']); start=0
    if resume:
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        if ck['config']!=c: raise ValueError('Resume config differs; explicit migration required')
        model.load_state_dict(ck['model'],strict=True); opt.load_state_dict(ck['optimizer']); start=ck['epoch']+1
        torch.set_rng_state(ck['rng']);
        if device.type=='cuda' and ck.get('cuda_rng'): torch.cuda.set_rng_state_all(ck['cuda_rng'])
    folder=Path(out); folder.mkdir(parents=True,exist_ok=True)
    print('parameters',sum(p.numel() for p in model.parameters()),'trainable',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    for epoch in range(start,tr['epochs']):
        ds.epoch=epoch; loader=DataLoader(ds,batch_size=tr['batch_size'],num_workers=tr['workers'],collate_fn=homogeneous_collate,pin_memory=device.type=='cuda',shuffle=False)
        opt.zero_grad(set_to_none=True); sums=[]
        for j,batch in enumerate(loader):
            z=batch['template'].to(device); x=batch['search'].to(device); boxes=batch['boxes'].to(device); p=None; n=x.shape[1]; loss_num=0.
            # Per-frame backward saves activation memory; previous feature detached only after current loss.
            group_size=min(tr['accum'],len(loader)-(j//tr['accum'])*tr['accum'])
            for i in range(n):
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and tr.get('amp',True)):
                    pred=model(z,x[:,i],batch['domain'],batch['rgb_indices'],p); loss=tracking_loss(pred,boxes[:,i])
                if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss {epoch}/{j}/{i}')
                (loss/(n*group_size)).backward(); loss_num+=loss.item()/n
                p=pred['implicit'].detach() if pred['implicit'] is not None else None
            if (j+1)%tr['accum']==0 or j+1==len(loader):
                norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],tr['clip'],error_if_nonfinite=True); opt.step(); opt.zero_grad(set_to_none=True)
            sums.append(loss_num)
        print(f'epoch {epoch+1} loss {np.mean(sums):.6f}',flush=True)
        ck={'epoch':epoch,'config':c,'model':model.state_dict(),'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
        tmp=folder/'latest.tmp'; torch.save(ck,tmp); tmp.replace(folder/'latest.pt')
    return model

class OnlineTracker:
    def __init__(self,net,c,device): self.net=net.eval(); self.c=c; self.device=device
    @torch.no_grad()
    def initialize(self,image,box,r):
        self.r=r; self.box=np.asarray(box,np.float32).copy(); self.p=None; d=self.c['data']; self.z=crop(image,box,d['template_size'],d['template_factor'])[0][None].to(self.device)
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda' and self.c['train'].get('amp',True)):
            self.cache=self.net.encode_view(self.z,r['domain'],r['rgb_indices']) if self.net.use_vision else None
        return self.box.copy()
    @torch.no_grad()
    def track(self,image):
        d=self.c['data']; x,meta,_=crop(image,self.box,d['search_size'],d['search_factor']); x=x[None].to(self.device)
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda' and self.c['train'].get('amp',True)):
            out=self.net(self.z,x,self.r['domain'],self.r['rgb_indices'],self.p,self.cache)
        box=decode(out,window=self.c.get('test',{}).get('hann',True))[0].cpu().numpy()
        if not np.isfinite(box).all() or (box[2:]<=0).any(): raise FloatingPointError('Invalid prediction')
        self.box=clip_box(map_back(box,meta),*image.shape[:2]); self.p=out['implicit']; return self.box.copy()

def metrics(pred,gt,visible):
    a=pred[visible]; b=gt[visible]
    if not len(a): raise ValueError('No valid frames for evaluation')
    inter=np.maximum(np.minimum(a[:,:2]+a[:,2:],b[:,:2]+b[:,2:])-np.maximum(a[:,:2],b[:,:2]),0).prod(1); iou=inter/np.maximum(a[:,2:].prod(1)+b[:,2:].prod(1)-inter,1e-8)
    dist=np.linalg.norm(a[:,:2]+a[:,2:]/2-b[:,:2]-b[:,2:]/2,axis=1); th=np.linspace(0,1,21); curve=(iou[:,None]>th[None,:]).mean(0)
    return dict(auc=float(curve.mean()),dp20=float((dist<=20).mean()),success=curve.tolist(),frames=len(a))

def evaluate(c,manifest,checkpoint,out,device):
    rows=read_manifest(manifest); check_rows(rows,c); net=build(c,device); ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if ck['config']['model']!=c['model'] or ck['config']['data']!=c['data']: raise ValueError('Checkpoint architecture/data config mismatch')
    net.load_state_dict(ck['model'],strict=True); tracker=OnlineTracker(net,c,device); out=Path(out); out.mkdir(parents=True,exist_ok=True); results=[]
    for r in rows:
        if not r['visible'][0]: raise ValueError('Initial frame requires valid box')
        pred=[tracker.initialize(read_cube(r['frames'][0],r),r['boxes'][0],r)]; elapsed=0
        for f in r['frames'][1:]:
            image=read_cube(f,r); start=time.perf_counter(); pred.append(tracker.track(image)); elapsed+=time.perf_counter()-start
        pred=np.stack(pred); np.savetxt(out/(r['name']+'.txt'),pred,fmt='%.6f',delimiter=',')
        valid=r['visible'].copy()
        if not c.get('test',{}).get('include_initial',True): valid[0]=False
        scores=metrics(pred,r['boxes'],valid); results.append(dict(name=r['name'],domain=r['domain'],fps=(len(pred)-1)/max(elapsed,1e-9),**scores))
    def avg(rs): return {k:float(np.mean([r[k] for r in rs])) for k in ('auc','dp20','fps')}
    summary={'overall':avg(results),'domains':{d:avg([r for r in results if r['domain']==d]) for d in sorted({r['domain'] for r in results})},'sequences':results,'protocol':'sequence-macro OPE; AUC mean over 21 strict IoU thresholds; DP <=20 native pixels; FPS crop+model+decode, excludes image IO'}
    (out/'metrics.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary['overall'])); return summary
