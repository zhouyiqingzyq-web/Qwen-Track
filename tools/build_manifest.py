"""Build one manifest for one domain/split. No guessed bands or official splits."""
import argparse,json,re
from pathlib import Path
import numpy as np

def natural(p): return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)',p.name)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--out',required=True); p.add_argument('--domain',required=True); p.add_argument('--bands',type=int,required=True); p.add_argument('--layout',choices=['CHW','HWC','CHW_RGB_HSI','HWC_RGB_HSI','mosaic'],required=True); p.add_argument('--divisor',type=float,required=True); p.add_argument('--rgb-indices',nargs=3,type=int,required=True); p.add_argument('--frames',required=True,help='Glob relative to sequence folder, e.g. img/*.npy'); p.add_argument('--gt',required=True); p.add_argument('--delimiter',default='comma',choices=['comma','space','tab']); p.add_argument('--one-based',action='store_true'); p.add_argument('--box-scale',type=float,default=1.0,help='Explicit coordinate conversion, e.g. 0.25 for 4x4 mosaic GT in raw pixels'); p.add_argument('--mat-key'); p.add_argument('--mosaic-size',type=int); p.add_argument('--mosaic-order',nargs='+',type=int); a=p.parse_args(); rows=[]
    for s in sorted(Path(a.root).resolve().iterdir()):
        if not s.is_dir(): continue
        frames=sorted(s.glob(a.frames),key=natural)
        if not frames: raise ValueError(f'No matching frames in {s}')
        boxes=np.loadtxt(s/a.gt,delimiter={'comma':',','space':None,'tab':'\t'}[a.delimiter],ndmin=2)
        if boxes.shape!=(len(frames),4): raise ValueError(f'{s}: GT must be aligned xywh, got {boxes.shape} for {len(frames)} frames')
        if a.one_based: boxes[:,:2]-=1
        boxes*=a.box_scale
        r=dict(name=a.domain+'_'+s.name,domain=a.domain,bands=a.bands,layout=a.layout,divisor=a.divisor,rgb_indices=a.rgb_indices,frames=[str(f) for f in frames],boxes=boxes.tolist())
        if a.mat_key: r['mat_key']=a.mat_key
        if a.layout=='mosaic':
            if not a.mosaic_size or a.mosaic_order is None or len(a.mosaic_order)!=a.bands: raise ValueError('Provide exact mosaic geometry and band order')
            r.update(mosaic_size=a.mosaic_size,mosaic_order=a.mosaic_order)
        rows.append(r)
    if not rows: raise ValueError('No sequences found')
    Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(rows,indent=2)); print(f'{len(rows)} sequences -> {a.out}')
if __name__=='__main__': main()
