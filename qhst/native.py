"""Native spectral branch; official DaSSP adapter or explicit smoke-only surrogate."""
from pathlib import Path
import torch
from torch import nn

class OfficialDaSSP(nn.Module):
    def __init__(self,cfg,data):
        super().__init__()
        if cfg.get('repo', 'bundled') != 'bundled':
            raise ValueError('Use repo: bundled; the DaSSP/ViPT source is copied into this project')
        root = Path(__file__).resolve().parents[1]
        if not (root/'lib/models/vipt/ostrack_prompt.py').is_file():
            raise FileNotFoundError(f'DaSSP/ViPT source missing under {root}')
        def source_path(value):
            path = Path(value).expanduser()
            return root/path if not path.is_absolute() else path
        from lib.config.vipt.config import cfg as dc,update_config_from_file
        from lib.models.vipt import build_viptrack
        update_config_from_file(str(source_path(cfg['yaml'])))
        if dc.MODEL.BACKBONE.TYPE!='vit_base_patch16_224_ce_prompt_all': raise ValueError('This adapter requires the all-domain DaSSP variant')
        if dc.DATA.SEARCH.SIZE!=data['search_size'] or dc.DATA.TEMPLATE.SIZE!=data['template_size'] or dc.MODEL.BACKBONE.STRIDE!=16: raise ValueError('DaSSP crop sizes/stride must match project config and checkpoint')
        self.net=build_viptrack(dc,training=False)
        # Require an exact match for the configured checkpoint; no silent fallback.
        weights=torch.load(source_path(cfg['checkpoint']),map_location='cpu',weights_only=True)
        self.net.load_state_dict(weights['net'] if 'net' in weights else weights,strict=True)
        self.dim=self.net.backbone.embed_dim
        self.net.requires_grad_(False)
        count=0
        for n,p in self.net.backbone.named_parameters():
            if any(n.startswith(s) for s in cfg['train_prefixes']): p.requires_grad_(True); count+=p.numel()
        if not count: raise RuntimeError('No DaSSP prompt/adapter parameter matched')
        self.net.box_head.requires_grad_(True)
        self.register_buffer('mean',torch.tensor(cfg['rgb_mean']).view(1,3,1,1),persistent=False)
        self.register_buffer('std',torch.tensor(cfg['rgb_std']).view(1,3,1,1),persistent=False)
    def train(self,mode=True):
        super().train(mode); self.net.backbone.eval()
        # Keep frozen backbone deterministic; train prompt subtrees (including norms).
        for name,mod in self.net.backbone.named_children():
            if any(p.requires_grad for p in mod.parameters()): mod.train(mode)
        # Small batches: keep running BN stats fixed, affine can still train.
        for m in self.net.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm): m.eval()
        return self
    def forward(self,z,x,rgb_indices,domain,rgb_pair=None):
        def pack(a,rgb):
            c=a.shape[1]; mean=self.mean.repeat(1,(c+2)//3,1,1)[:,:c]; std=self.std.repeat(1,(c+2)//3,1,1)[:,:c]
            return torch.cat([(rgb-self.mean)/self.std,(a-mean)/std],1)
        rz,rx=rgb_pair if rgb_pair is not None else (z[:,rgb_indices],x[:,rgb_indices])
        if z.shape[1] not in (15,16,25): raise ValueError('Official all-domain DaSSP expects 15/16/25 native bands')
        f,_=self.net.backbone(z=pack(z,rz),x=pack(x,rx),ce_keep_rate=1.0,train_data_type=domain)
        nz=z.shape[-1]**2//256; nx=x.shape[-1]**2//256
        if f.shape[1]!=nz+nx: raise RuntimeError(f'Unexpected DaSSP token shape {f.shape}')
        return f[:,:nz],f[:,nz:]
    def predict(self,f):
        # Call center head on search features only (forward_head takes last N).
        if self.net.head_type!='CENTER': raise ValueError('CENTER head required')
        out=self.net.forward_head(f,None)
        return dict(score=out['score_map'],size=out['size_map'],offset=out['offset_map'],
                    pred_boxes=out['pred_boxes'])

class TinyNative(nn.Module):
    def __init__(self,domains,dim=32):
        super().__init__(); self.dim=dim
        self.stems=nn.ModuleDict({k:nn.Conv2d(v,dim,16,16) for k,v in domains.items()})
        self.prompt=nn.Linear(dim,dim); self.attn=nn.MultiheadAttention(dim,4,batch_first=True); self.norm=nn.LayerNorm(dim)
        self.head=nn.Linear(dim,5)
    def forward(self,z,x,rgb_indices,domain,rgb_pair=None):
        a=self.stems[domain](z).flatten(2).transpose(1,2); b=self.stems[domain](x).flatten(2).transpose(1,2)
        q=torch.cat([a,b],1); q=self.norm(q+self.prompt(q)+self.attn(q,q,q,need_weights=False)[0]); return q[:,:a.shape[1]],q[:,a.shape[1]:]
    def predict(self,f):
        b,n,d=f.shape; h=int(n**.5); v=self.head(f).transpose(1,2).reshape(b,5,h,h)
        return dict(score=v[:,:1].sigmoid(),size=v[:,1:3].sigmoid(),offset=v[:,3:5].sigmoid())
