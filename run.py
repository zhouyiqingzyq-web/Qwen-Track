import argparse
import torch
from qhst.engine import read_cfg,train,evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['train','test']); p.add_argument('--config',required=True); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True); p.add_argument('--checkpoint'); p.add_argument('--device',default='cuda'); a=p.parse_args(); c=read_cfg(a.config); device=torch.device(a.device)
    if a.mode=='train': train(c,a.manifest,a.out,device,a.checkpoint)
    else:
        if not a.checkpoint: p.error('test requires --checkpoint')
        evaluate(c,a.manifest,a.checkpoint,a.out,device)
if __name__=='__main__': main()
