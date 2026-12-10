import argparse
import torch
from qhst.engine import read_cfg,build
from qhst.loss import tracking_loss

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--device',default='cuda'); p.add_argument('--domain',default='VIS'); a=p.parse_args(); c=read_cfg(a.config); device=torch.device(a.device); m=build(c,device); m.train(); d=c['data']; n=c['model']['domains'][a.domain]; z=torch.rand(1,n,d['template_size'],d['template_size'],device=device); x=torch.rand(1,n,d['search_size'],d['search_size'],device=device); gt=torch.tensor([[.35,.35,.3,.3]],device=device); previous=None; m.zero_grad(set_to_none=True)
    for _ in range(2):
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and c['train']['amp']): o=m(z,x,a.domain,[0,n//2,n-1],previous); loss=tracking_loss(o,gt)
        loss.backward(); previous=o['implicit'].detach() if o['implicit'] is not None else None
    bad=[]; groups={}
    for name,param in m.named_parameters():
        g=name.split('.')[0]; a0=groups.setdefault(g,[0,0,0]); a0[0]+=param.numel(); a0[1]+=param.numel() if param.requires_grad else 0
        if param.grad is not None:
            if not param.requires_grad or not torch.isfinite(param.grad).all(): bad.append(name)
            if param.grad.abs().max()>0: a0[2]+=param.numel()
    for k,v in groups.items(): print(k,'total/trainable/nonzero_grad_numel',v)
    if bad: raise RuntimeError(f'Bad gradients: {bad}')
    for k in ['views','fusion','condition','history','query','context_out','implicit_out','key','rel_query','rel_value']:
        if k in groups and groups[k][2]==0 and c['model'].get('context',True) and c['model'].get('spectral_condition',True): raise RuntimeError(f'No effective gradient: {k}')
    print('Gradient check passed. Inactive domain heads may correctly have grad=None.')
    if device.type=='cuda': print('peak allocated GB',torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__': main()
