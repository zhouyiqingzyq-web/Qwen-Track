"""Explicit manifests, native cubes, reversible square crops and causal sparse sampling."""
import json, math, re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2


def read_manifest(path):
    p = Path(path).resolve(); rows = json.loads(p.read_text())
    if not isinstance(rows,list) or not rows: raise ValueError(f'Empty manifest: {p}')
    seen=set()
    for r in rows:
        for k in ('name','domain','frames','boxes','layout','divisor','bands','rgb_indices'):
            if k not in r: raise ValueError(f'{p}: missing {k}')
        if r['name'] in seen or not re.fullmatch(r'[A-Za-z0-9_.-]+',r['name']) or r['name'] in ('.','..'): raise ValueError('Unsafe/duplicate sequence name')
        seen.add(r['name']); r['frames']=[str((p.parent / f).resolve()) for f in r['frames']]
        if not all(Path(f).is_file() for f in r['frames']): raise FileNotFoundError(f"Missing frame in {r['name']}")
        if len(set(r['frames'])) != len(r['frames']): raise ValueError('Repeated frame path')
        r['boxes']=np.asarray(r['boxes'],np.float32)
        if r['boxes'].shape != (len(r['frames']),4) or len(r['frames'])==0: raise ValueError('Frame/box count mismatch')
        if not np.isfinite(r['divisor']) or r['divisor']<=0: raise ValueError('Invalid divisor')
        if len(r['rgb_indices'])!=3 or min(r['rgb_indices'])<0 or max(r['rgb_indices'])>=r['bands']: raise ValueError('Invalid pseudo RGB band indices')
        r['visible']=np.asarray(r.get('visible',[True]*len(r['frames'])),bool)
        if r['visible'].shape!=(len(r['frames']),): raise ValueError('Visibility length mismatch')
        r['visible'] &= np.isfinite(r['boxes']).all(1)&(r['boxes'][:,2:]>0).all(1)
    return rows


def read_cube(path,r):
    path=Path(path); ext=path.suffix.lower()
    if ext=='.npy': a=np.load(path,allow_pickle=False)
    elif ext=='.mat':
        from scipy.io import loadmat
        if 'mat_key' not in r: raise ValueError('Specify mat_key explicitly')
        a=loadmat(path)[r['mat_key']]
    elif ext in ('.png','.tif','.tiff'):
        a=np.asarray(Image.open(path))
    else: raise ValueError(f'Unsupported format {ext}; convert to native .npy')
    layout=r['layout']
    if layout in ('CHW','CHW_RGB_HSI'):
        if a.ndim!=3: raise ValueError('Expected CHW cube')
        a=a.transpose(1,2,0)
    elif layout=='mosaic':
        # Native superpixel resolution, not demosaicing or interpolation.
        if a.ndim!=2: raise ValueError('Expected single channel mosaic')
        m=int(r['mosaic_size']); order=r['mosaic_order']
        if m<1 or a.shape[0]%m or a.shape[1]%m or len(set(order))!=len(order) or any(i<0 or i>=m*m for i in order): raise ValueError('Invalid mosaic geometry/order')
        a=np.stack([a[i//m::m,i%m::m] for i in order],axis=-1)
    elif layout not in ('HWC','HWC_RGB_HSI'): raise ValueError(f'Unknown layout {layout}')
    expected=r['bands']+(3 if layout.endswith('_RGB_HSI') else 0)
    if a.ndim!=3 or a.shape[-1]!=expected: raise ValueError(f'{path}: shape {a.shape} != configured bands {r["bands"]}')
    a=a.astype(np.float32)/float(r['divisor'])
    if not np.isfinite(a).all(): raise ValueError(f'Nonfinite cube: {path}')
    if a.min() < -1e-5 or a.max()>1.0001: raise ValueError(f'{path}: values outside [0,1]; check divisor')
    return np.clip(a,0,1)


def crop(cube, center_box, size, factor, gt=None, rng=None, center_jitter=0., scale_jitter=0.):
    x,y,w,h=map(float,center_box)
    if not np.isfinite([x,y,w,h]).all() or min(w,h)<=0: raise ValueError('Invalid crop box')
    cx=x+w/2; cy=y+h/2; side=max(2.,math.sqrt(w*h)*factor)
    if rng is not None:
        side*=math.exp(float(np.clip(rng.normal()*scale_jitter,-2,2)))
        cx+=float(rng.uniform(-.5,.5))*math.sqrt(w*h)*center_jitter
        cy+=float(rng.uniform(-.5,.5))*math.sqrt(w*h)*center_jitter
    # Map output pixel centers to input pixel centers; padding=0.
    left=cx-side/2; top=cy-side/2; step=side/size
    matrix=np.array([[step,0,left+step/2-.5],[0,step,top+step/2-.5]],np.float32)
    patch=np.stack([cv2.warpAffine(cube[:,:,c],matrix,(size,size),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT) for c in range(cube.shape[-1])],axis=0)
    meta=np.array([left,top,side],np.float32)
    label=None if gt is None else (np.asarray(gt,np.float32)-np.array([left,top,0,0],np.float32))/side
    return torch.from_numpy(patch),meta,label


def map_back(box,meta):
    a=np.asarray(box,np.float32)*meta[2]; a[:2]+=meta[:2]; return a


def clip_box(b,h,w):
    x,y,bw,bh=map(float,b)
    x1=np.clip(x,0,max(w-1,0)); y1=np.clip(y,0,max(h-1,0)); x2=np.clip(x+bw,x1+1,w); y2=np.clip(y+bh,y1+1,h)
    return np.array([x1,y1,x2-x1,y2-y1],np.float32)


class SparseHOT(Dataset):
    def __init__(self,rows,cfg,seed=0):
        self.rows=rows; self.cfg=cfg; self.seed=seed; self.epoch=0; self.valid=[]
        n=cfg['num_search']; gap=cfg['max_interval']
        for r in rows:
            ids=np.flatnonzero(r['visible']); anchors=[(int(t),ids[(ids>t)&(ids<=t+gap)]) for t in ids]
            self.valid.append([(t,a) for t,a in anchors if len(a)>=n])
        self.eligible=[i for i,v in enumerate(self.valid) if v]
        if not self.eligible: raise ValueError('No sequence has enough ordered visible frames in max_interval')
    def __len__(self): return self.cfg['samples_per_epoch']
    def __getitem__(self,idx):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,idx])); c=self.cfg
        for _ in range(20):
            ri=int(rng.choice(self.eligible)); r=self.rows[ri]; choices=self.valid[ri]; ti,avail=choices[int(rng.integers(len(choices)))]; ids=np.sort(rng.choice(avail,c['num_search'],replace=False))
            z,_,_=crop(read_cube(r['frames'][ti],r),r['boxes'][ti],c['template_size'],c['template_factor']); xs=[]; ys=[]
            for i in ids:
                b=r['boxes'][i]; image=read_cube(r['frames'][i],r)
                for attempt in range(10):
                    x,_,y=crop(image,b,c['search_size'],c['search_factor'],b,rng,c['center_jitter'],c['scale_jitter'])
                    center=y[:2]+y[2:]/2
                    if (center>=0).all() and (center<1).all(): break
                else: break
                xs.append(x); ys.append(y)
            if len(xs)==len(ids): return dict(template=z,search=torch.stack(xs),boxes=torch.tensor(np.stack(ys)),domain=r['domain'],rgb_indices=r['rgb_indices'])
        raise RuntimeError('Could not generate valid training crops')


def homogeneous_collate(batch):
    if len({(x['domain'],tuple(x['rgb_indices']),x['template'].shape[0]) for x in batch})!=1: raise ValueError('Use batch_size=1 or homogeneous domain batches')
    return {k:torch.stack([x[k] for x in batch]) for k in ('template','search','boxes')} | {'domain':batch[0]['domain'],'rgb_indices':batch[0]['rgb_indices']}
