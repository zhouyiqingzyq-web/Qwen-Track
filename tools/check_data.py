import argparse
from qhst.data import read_manifest,read_cube
from qhst.engine import read_cfg,check_rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--train',required=True); p.add_argument('--test',required=True); a=p.parse_args(); c=read_cfg(a.config); tr=read_manifest(a.train); te=read_manifest(a.test)
    if set(f for r in tr for f in r['frames']) & set(f for r in te for f in r['frames']): raise ValueError('Train/test frame path overlap')
    if {r['name'] for r in tr}&{r['name'] for r in te}: raise ValueError('Train/test sequence name overlap')
    for split,rows in [('train',tr),('test',te)]:
        check_rows(rows,c)
        for r in rows:
            shapes=set()
            for f in r['frames']: shapes.add(read_cube(f,r).shape)
            if len(shapes)!=1: raise ValueError(f"Variable shape {r['name']}: {shapes}")
            if split=='test' and not r['visible'][0]: raise ValueError('Missing first frame GT')
            h,w,_=next(iter(shapes)); b=r['boxes'][r['visible']]; ctr=b[:,:2]+b[:,2:]/2
            if ((ctr<0).any(1)|(ctr[:,0]>=w)|(ctr[:,1]>=h)).any(): raise ValueError(f"GT center outside native cube {r['name']}; verify coordinate scale")
        print(split,len(rows),'sequences: passed')
if __name__=='__main__': main()
