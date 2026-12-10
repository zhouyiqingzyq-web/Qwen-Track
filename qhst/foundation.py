"""Qwen native modules (Transformers 4.57.3), no text generation or KV cache."""
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def pack_patches(x,p=16,m=2,t=2):
    b,c,h,w=x.shape
    if h%(p*m) or w%(p*m): raise ValueError('Image sizes must be divisible by patch * merge')
    gh,gw=h//p,w//p
    # B,C,GH/M,M,P,GW/M,M,P -> merge-block order, then C,T,P,P
    x=x.reshape(b,c,gh//m,m,p,gw//m,m,p).permute(0,2,5,3,6,1,4,7).contiguous()
    x=x.unsqueeze(-3).expand(-1,-1,-1,-1,-1,-1,t,-1,-1).reshape(-1,c*t*p*p)
    grid=torch.tensor([[1,gh,gw]]*b,device=x.device,dtype=torch.long)
    return x,grid


def unshuffle(x,b,h,w,m):
    return x.reshape(b,h//m,w//m,m,m,-1).permute(0,1,3,2,4,5).reshape(b,h*w,-1)


def spatial_positions(b,zh,zw,xh,xw,k,device):
    # First plane is ordinary sequential index for causal masking; last 3 are MRoPE.
    def image(h,w,offset):
        y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        return torch.stack([torch.zeros_like(y),y,x]).flatten(1)+offset
    def plain(n,offset): return torch.arange(offset,offset+n,device=device).expand(3,-1)
    z=image(zh,zw,0); start=max(zh,zw); hist=plain(k,start); x=image(xh,xw,start+k); q=plain(k,start+k+max(xh,xw))
    pos=torch.cat([z,hist,x,q],1); seq=torch.arange(pos.shape[1],device=device)[None,:]
    return torch.cat([seq,pos],0)[:,None,:].expand(-1,b,-1).contiguous()


def load_prefix(module,root,prefix):
    from safetensors import safe_open
    root=Path(root); files=sorted(root.glob('*.safetensors'))
    if not files: raise FileNotFoundError(f'No safetensors in {root}')
    target=module.state_dict(); loaded=set()
    with torch.no_grad():
        for f in files:
            with safe_open(str(f),framework='pt',device='cpu') as handle:
                for key in handle.keys():
                    if not key.startswith(prefix): continue
                    name=key[len(prefix):]
                    if name not in target: continue
                    if name in loaded: raise ValueError(f'Duplicate weight: {key}')
                    v=handle.get_tensor(key)
                    if v.shape!=target[name].shape: raise ValueError(f'Shape mismatch {key}: {v.shape} vs {target[name].shape}')
                    target[name].copy_(v); loaded.add(name)
    missing=set(target)-loaded
    if missing: raise RuntimeError(f'Missing weights for {prefix}: {sorted(missing)[:20]} ({len(missing)} total)')
    print(f'Loaded {len(loaded)} tensors for {prefix}',flush=True)


def read_preprocessor_config(root, vision_config):
    path = Path(root) / 'preprocessor_config.json'
    if not path.is_file():
        raise FileNotFoundError(f'Official Qwen preprocessor_config.json is required: {path}')
    params = json.loads(path.read_text())
    expected = {'patch_size': vision_config.patch_size,
                'temporal_patch_size': vision_config.temporal_patch_size,
                'merge_size': vision_config.spatial_merge_size}
    for key, value in expected.items():
        if params.get(key) != value:
            raise ValueError(f'Qwen preprocessor {key} must match vision config ({value})')
    if params.get('processor_class') != 'Qwen3VLProcessor' or params.get('image_processor_type') != 'Qwen2VLImageProcessorFast':
        raise ValueError('Unexpected Qwen3-VL processor implementation')
    for key in ('image_mean', 'image_std'):
        values = params.get(key)
        if (not isinstance(values, list) or len(values) != 3
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in values)
                or (key == 'image_std' and any(value <= 0 for value in values))):
            raise ValueError(f'Official Qwen preprocessor {key} must contain three finite values')
    return params


class QwenFoundation(nn.Module):
    def __init__(self,cfg,context_enabled=True):
        super().__init__()
        import transformers
        if transformers.__version__!='4.57.3': raise RuntimeError('Pin transformers==4.57.3 for native Qwen interfaces')
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel,Qwen3VLTextModel
        root=Path(cfg['weights']); conf=Qwen3VLConfig.from_dict(json.loads((root/'config.json').read_text()))
        v=conf.vision_config; t=conf.text_config; depth=int(cfg.get('decoder_layers',4))
        params=read_preprocessor_config(root,v)
        full_decoder_depth=t.num_hidden_layers
        if v.patch_size!=16 or v.spatial_merge_size!=2 or v.temporal_patch_size!=2 or v.in_channels!=3: raise ValueError('Unsupported Qwen vision geometry')
        if context_enabled and not 4<=depth<=t.num_hidden_layers: raise ValueError('Use >=4 layers to read all 3 DeepStack injections')
        self.vdim=v.hidden_size; self.ddim=t.hidden_size; self.indices=list(v.deepstack_visual_indexes)
        if len(self.indices)!=3: raise ValueError('Expected three Qwen DeepStack vision levels')
        v._attn_implementation='sdpa'; t._attn_implementation='sdpa'; t.num_hidden_layers=depth; t.use_cache=False
        # Avoid allocating the original vocabulary table; input embeddings are supplied directly.
        t.vocab_size=1; t.pad_token_id=None
        self.vision=Qwen3VLVisionModel(v); load_prefix(self.vision,root,'model.visual.')
        self.decoder=None
        self.train_decoder=context_enabled and bool(cfg.get('train_decoder',False))
        if context_enabled:
            self.decoder=Qwen3VLTextModel(t); self.decoder.embed_tokens=nn.Identity()
            # The pretrained final RMSNorm belongs after all 28 layers. A
            # truncated prefix should expose the raw intermediate hidden state
            # used by the next layer in the full model. Tracking projections
            # in model.py apply their own trainable LayerNorm.
            if depth<full_decoder_depth: self.decoder.norm=nn.Identity()
            init=cfg.get('decoder_init','pretrained')
            if init=='pretrained': load_prefix(self.decoder,root,'model.language_model.')
            elif init!='random': raise ValueError('decoder_init must be pretrained or random')
        self.use_checkpoint=cfg.get('checkpoint',True)
        self.vision.requires_grad_(False)
        if self.decoder is not None: self.decoder.requires_grad_(self.train_decoder)
        self.eval()
        self.register_buffer('mean',torch.tensor(params['image_mean']).view(1,3,1,1),persistent=False)
        self.register_buffer('std',torch.tensor(params['image_std']).view(1,3,1,1),persistent=False)
    def train(self,mode=True):
        super().train(False)
        if self.decoder is not None: self.decoder.train(mode and self.train_decoder)
        return self
    def encode(self,x):
        b,_,h,w=x.shape; gh,gw=h//16,w//16
        patches,grid=pack_patches((x-self.mean)/self.std)
        cache={}; handles=[]
        for i in self.indices:
            handles.append(self.vision.blocks[i].register_forward_hook(lambda mod,inp,out,i=i:cache.__setitem__(i,out)))
        try:
            merged,deep=self.vision(patches,grid_thw=grid)
        finally:
            for handle in handles: handle.remove()
        if set(cache)!=set(self.indices) or len(deep)!=3:
            raise RuntimeError('Qwen Vision hook/DeepStack output no longer matches the pinned interface')
        if merged.shape!=(b*(gh//2)*(gw//2),self.ddim):
            raise RuntimeError(f'Unexpected Qwen merged grid: {merged.shape}')
        if any(cache[i].shape!=(b*gh*gw,self.vdim) for i in self.indices):
            raise RuntimeError('Unexpected Qwen unmerged vision grid')
        levels=[unshuffle(cache[i],b,gh,gw,2) for i in self.indices]
        return levels,merged.reshape(b,-1,self.ddim),[d.reshape(b,-1,self.ddim) for d in deep]
    def context(self,seq,zdeep,xdeep,nz,nx,k,zh,xh):
        if self.decoder is None: raise RuntimeError('Qwen Decoder is disabled for this vision-only configuration')
        if seq.ndim!=3 or seq.shape[1]!=nz+nx+2*k or seq.shape[2]!=self.ddim:
            raise ValueError('Qwen context token shape does not match template/history/search/query lengths')
        if len(zdeep)!=len(xdeep) or len(zdeep) not in (0,3):
            raise ValueError('Qwen DeepStack must contain zero or three aligned levels')
        b=seq.shape[0]; pos=spatial_positions(b,zh,zh,xh,xh,k,seq.device)
        mask=torch.zeros(b,seq.shape[1],device=seq.device,dtype=torch.bool); mask[:,:nz]=True; mask[:,nz+k:nz+k+nx]=True
        deep=[torch.cat([a,d],dim=1).reshape(-1,self.ddim) for a,d in zip(zdeep,xdeep)]
        dtype=next(self.decoder.parameters()).dtype
        def run(s,*ds):
            return self.decoder(inputs_embeds=s,position_ids=pos,visual_pos_masks=mask,deepstack_visual_embeds=list(ds),use_cache=False,return_dict=True).last_hidden_state
        if self.use_checkpoint and torch.is_grad_enabled() and seq.requires_grad: return checkpoint(run,seq.to(dtype),*deep,use_reentrant=False)
        return run(seq.to(dtype),*deep)


class TinyFoundation(nn.Module):
    """Random small mock, for CPU smoke checks ONLY, not Qwen or a paper baseline."""
    def __init__(self,cfg):
        super().__init__(); self.vdim=cfg.get('mock_dim',32); self.ddim=self.vdim; d=self.ddim
        self.patch=nn.Conv2d(3,d,16,16); self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(d,d),nn.GELU()) for _ in range(3)])
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d,4,2*d,dropout=0,batch_first=True,norm_first=True) for _ in range(4)])
        self.requires_grad_(False)
    def encode(self,x):
        b,_,h,w=x.shape; y=self.patch(x).flatten(2).transpose(1,2); levels=[]; ds=[]
        for block in self.blocks:
            y=y+block(y); levels.append(y); ds.append(F.avg_pool2d(y.transpose(1,2).reshape(b,-1,h//16,w//16),2).flatten(2).transpose(1,2))
        return levels,ds[-1],ds
    def context(self,seq,zdeep,xdeep,nz,nx,k,zh,xh):
        mask=torch.ones(seq.shape[1],seq.shape[1],device=seq.device,dtype=torch.bool).triu(1)
        for i,l in enumerate(self.layers):
            seq=l(seq,src_mask=mask)
            if i<len(zdeep): seq=seq+torch.cat([zdeep[i],torch.zeros_like(seq[:,nz:nz+k]),xdeep[i],torch.zeros_like(seq[:,-k:])],1)
        return seq
