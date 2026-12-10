import json
from pathlib import Path
import numpy as np

def main():
    root=Path('demo'); root.mkdir(exist_ok=True); rows=[]; rng=np.random.default_rng(42)
    for domain,c in [('VIS',16),('NIR',25),('RedNIR',15)]:
        for split in ('train','test'):
            name=domain+'_'+split; folder=root/name; folder.mkdir(exist_ok=True); files=[]; boxes=[]
            for i in range(10):
                x=10+i; y=15+i//2; a=rng.random((64,80,c),dtype=np.float32)*.15; a[y:y+12,x:x+12,:]=np.linspace(.35,.95,c)[None,None,:]; f=folder/f'{i:04d}.npy'; np.save(f,a); files.append(str(f.relative_to(root))); boxes.append([x,y,12,12])
            rows.append(dict(name=name,domain=domain,frames=files,boxes=boxes,layout='HWC',divisor=1,bands=c,rgb_indices=[0,c//2,c-1]))
    for split in ('train','test'): (root/f'{split}.json').write_text(json.dumps([r for r in rows if r['name'].endswith('_'+split)],indent=2))
if __name__=='__main__': main()
