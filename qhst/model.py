import torch
from torch import nn
from torch.nn import functional as F
from .native import OfficialDaSSP,TinyNative
from .foundation import QwenFoundation,TinyFoundation

def down(x,h):
    if x.ndim!=3 or h<2 or h%2 or x.shape[1]!=h*h:
        raise ValueError(f'Invalid dense grid for 2x pooling: tokens={x.shape}, side={h}')
    return F.avg_pool2d(x.transpose(1,2).reshape(x.shape[0],-1,h,h),2).flatten(2).transpose(1,2)

def up(x,h):
    if x.ndim!=3 or h<1: raise ValueError('Expected B×N×D tokens and positive output side')
    b,n,d=x.shape; s=int(n**.5)
    if s*s!=n: raise ValueError(f'Cannot upsample non-square token grid: {n}')
    return F.interpolate(x.transpose(1,2).reshape(b,d,s,s),size=(h,h),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)

class TrackerNet(nn.Module):
    def __init__(self,cfg):
        super().__init__(); c=cfg['model']; self.mode=c['mode']; self.use_context=c.get('context',True); self.propagate=c.get('propagate',True); self.use_vision=c.get('vision',True); self.spectral_condition=c.get('spectral_condition',True); self.deepstack=c.get('deepstack',True)
        self.condition_source=c.get('spectral_condition_source','fused')
        if self.condition_source not in ('native','fused'): raise ValueError('spectral_condition_source must be native or fused')
        if self.use_context and not self.use_vision: raise ValueError('Context requires vision')
        self.native=OfficialDaSSP(c['dassp'],cfg['data']) if self.mode=='official' else TinyNative(c['domains'],c.get('mock_dim',32)) if self.mode=='smoke' else None
        if self.native is None: raise ValueError('Unknown mode')
        d=self.native.dim; k=c['tokens']; self.k=k; self.d=d; self.domains=c['domains']
        if self.use_vision:
            self.foundation=QwenFoundation(c['qwen'],context_enabled=self.use_context) if self.mode=='official' else TinyFoundation(c)
            v=self.foundation.vdim; h=self.foundation.ddim
            # Residual pseudo-color adaptation: start from explicit band selection.
            self.views=nn.ModuleDict({name:nn.Sequential(nn.Conv2d(n,32,1),nn.GELU(),nn.Conv2d(32,3,1)) for name,n in self.domains.items()})
            self.fusion=nn.ModuleList([nn.Sequential(nn.LayerNorm(v),nn.Linear(v,d)) for _ in range(3)])
            self.fusion_gain=nn.Parameter(torch.full((3,),.01))
            if self.use_context:
                if self.spectral_condition:
                    self.condition=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h)); self.condition_gain=nn.Parameter(torch.tensor(.01))
                self.history=nn.Linear(d,h); self.query=nn.Parameter(torch.randn(1,k,h)*.02); self.initial=nn.Parameter(torch.randn(1,k,d)*.02)
                self.context_out=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,d)); self.implicit_out=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,d))
                self.context_gain=nn.Parameter(torch.tensor(.01))
        # Lightweight ODTrack-style comparison, no Qwen decoder needed.
        if not self.use_context and self.propagate:
            self.initial=nn.Parameter(torch.randn(1,k,d)*.02); self.query=nn.Parameter(torch.randn(1,k,d)*.02)
            self.local=nn.MultiheadAttention(d,4,batch_first=True); self.local_norm=nn.LayerNorm(d)
        if self.use_context or self.propagate:
            self.key=nn.Linear(d,128); self.rel_query=nn.Linear(d,128); self.rel_value=nn.Linear(d,d); self.mod_gain=nn.Parameter(torch.tensor(.01))
    def train(self,mode=True):
        super().train(mode)
        if self.use_vision:
            self.foundation.train(mode) if self.mode=='official' else self.foundation.eval()
        return self
    def split_input(self,x,domain,rgb_indices):
        n=self.domains[domain]
        if len(rgb_indices)!=3 or min(rgb_indices)<0 or max(rgb_indices)>=n:
            raise ValueError('Invalid pseudo RGB band indices')
        if x.shape[1]==n+3: return x[:,3:],x[:,:3]
        if x.shape[1]==n: return x,x[:,rgb_indices]
        raise ValueError("Native/packed band count mismatch")
    def encode_view(self,x,domain,rgb_indices):
        # differentiable range-preserving perturbation (not detached).
        x,rgb=self.split_input(x,domain,rgb_indices); rgb=rgb.clamp(.001,.999); view=(torch.logit(rgb)+.1*self.views[domain](x)).sigmoid()
        return self.foundation.encode(view)
    def fuse(self,f,levels):
        if len(levels)!=len(self.fusion):
            raise ValueError(f'Expected {len(self.fusion)} vision levels, got {len(levels)}')
        for g,p,x in zip(self.fusion_gain,self.fusion,levels):
            if x.ndim!=3 or x.shape[:2]!=f.shape[:2] or x.shape[-1]!=p[0].normalized_shape[0]:
                raise ValueError(f'Vision/native grid mismatch: {x.shape} vs {f.shape}')
            f=f+g*p(x)
        return f
    def forward(self,z,x,domain,rgb_indices,previous=None,template_cache=None):
        if domain not in self.domains or x.ndim!=4 or z.ndim!=4 or x.shape[0]!=z.shape[0] or x.shape[1]!=z.shape[1]:
            raise ValueError('Domain/batch/band mismatch')
        if (z.shape[-2]!=z.shape[-1] or x.shape[-2]!=x.shape[-1]
                or z.shape[-1]%32 or x.shape[-1]%32):
            raise ValueError('Template and search must be square with sides divisible by 32')
        if previous is not None and previous.shape!=(x.shape[0],self.k,self.d): raise ValueError('Invalid implicit feature shape')
        if previous is not None and previous.device!=x.device: raise ValueError('Implicit feature device mismatch')
        if template_cache is not None and not (self.use_vision and (self.use_context or self.propagate)):
            raise ValueError('Template cache requires an active template vision path')
        zn,rz=self.split_input(z,domain,rgb_indices); xn,rx=self.split_input(x,domain,rgb_indices)
        fz,fx=self.native(zn,xn,rgb_indices,domain,(rz,rx)); b=x.shape[0]; zh=z.shape[-1]//16; xh=x.shape[-1]//16
        native_fz,native_fx=fz,fx
        p=None
        if self.use_vision:
            if self.use_context or self.propagate:
                zl,zm,zd=template_cache if template_cache is not None else self.encode_view(z,domain,rgb_indices)
                fz=self.fuse(fz,zl)
            xl,xm,xd=self.encode_view(x,domain,rgb_indices)
            fx=self.fuse(fx,xl)
        if self.use_context:
            if self.spectral_condition:
                condition_z,condition_x=(native_fz,native_fx) if self.condition_source=='native' else (fz,fx)
                zm=zm+self.condition_gain*self.condition(down(condition_z,zh)); xm=xm+self.condition_gain*self.condition(down(condition_x,xh))
            hist=previous if self.propagate and previous is not None else self.initial.expand(b,-1,-1)
            seq=torch.cat([zm,self.history(hist),xm,self.query.expand(b,-1,-1)],1); nz=zm.shape[1]; nx=xm.shape[1]
            hidden=self.foundation.context(seq,zd if self.deepstack else [],xd if self.deepstack else [],nz,nx,self.k,zh//2,xh//2)
            p=self.implicit_out(hidden[:,-self.k:]); fx=fx+self.context_gain*up(self.context_out(hidden[:,nz+self.k:nz+self.k+nx]),xh)
        elif self.propagate:
            hist=previous if previous is not None else self.initial.expand(b,-1,-1); q=self.query.expand(b,-1,-1)+hist
            kv=torch.cat([fz,fx],1); p=self.local_norm(q+self.local(q,kv,kv,need_weights=False)[0])
        if p is not None:
            # Sigmoid per spatial/token relation, not softmax over singleton keys.
            rel=(self.key(fx)@self.rel_query(p).transpose(-1,-2))/128**.5
            fx=fx+self.mod_gain*(rel.sigmoid()@self.rel_value(p))/self.k
        out=self.native.predict(fx); out['implicit']=p if self.propagate else None
        return out
