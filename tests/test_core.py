import json
import numpy as np
import torch
from qhst.data import crop,map_back,read_cube,read_manifest,SparseHOT
from qhst.foundation import pack_patches,unshuffle,spatial_positions,load_prefix,read_preprocessor_config
from qhst.engine import read_cfg,metrics,OnlineTracker
from qhst.model import TrackerNet, down, up
from qhst.loss import tracking_loss
from lib.utils.focal_loss import FocalLoss
from lib.utils.heapmap_utils import generate_heatmap


def test_heatmap_boundary_centers_keep_positive_peak():
    boxes = torch.tensor([[[.95, .35, .1, .2], [0., 0., .02, .02]]])
    heat = generate_heatmap(boxes, patch_size=256, stride=16)[0]
    assert heat.shape == (2, 16, 16)
    assert heat[0, 7, 15] == 1
    assert heat[1, 0, 0] == 1
    assert (heat.flatten(1).amax(1) == 1).all()


def test_qwen_preprocessor_requires_official_geometry_and_statistics(tmp_path):
    from types import SimpleNamespace
    import pytest
    vision = SimpleNamespace(patch_size=16, temporal_patch_size=2, spatial_merge_size=2)
    with pytest.raises(FileNotFoundError, match="preprocessor_config"):
        read_preprocessor_config(tmp_path, vision)
    path = tmp_path / "preprocessor_config.json"
    params = dict(patch_size=16, temporal_patch_size=2, merge_size=2,
                  processor_class="Qwen3VLProcessor", image_processor_type="Qwen2VLImageProcessorFast",
                  image_mean=[.5] * 3, image_std=[.5] * 3)
    path.write_text(json.dumps(params))
    assert read_preprocessor_config(tmp_path, vision)["image_mean"] == [.5] * 3
    del params["image_std"]
    path.write_text(json.dumps(params))
    with pytest.raises(ValueError, match="image_std"):
        read_preprocessor_config(tmp_path, vision)

def test_patch_order():
    x=torch.arange(16.).reshape(1,1,4,4); p,g=pack_patches(x,p=1,m=2,t=2)
    assert p[:,0].tolist()==[0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15]
    assert torch.equal(p[:,0],p[:,1]); assert g.tolist()==[[1,4,4]]
    assert torch.equal(unshuffle(p[:,:1],1,4,4,2).flatten(),x.flatten())

def test_positions():
    p=spatial_positions(2,2,2,3,3,4,'cpu'); assert p.shape==(4,2,21); assert torch.equal(p[0,0],torch.arange(21)); assert p[1,0,:4].unique().numel()==1

def test_batched_patch_order_and_tracking_state_isolation():
    from qhst.config import read_cfg
    cfg=read_cfg('configs/smoke.yaml'); torch.manual_seed(31)
    model=TrackerNet(cfg).eval()
    z=torch.rand(2,16,64,64); x=torch.rand(2,16,96,96)
    previous=torch.randn(2,4,model.d)
    patches,grid=pack_patches(torch.stack([torch.zeros(3,32,32),torch.ones(3,32,32)]))
    assert grid.tolist()==[[1,2,2],[1,2,2]]
    assert (patches[:4]==0).all() and (patches[4:]==1).all()
    with torch.no_grad():
        together=model(z,x,'VIS',[0,5,15],previous)
        separate=[model(z[i:i+1],x[i:i+1],'VIS',[0,5,15],previous[i:i+1]) for i in range(2)]
    for key in ('score','size','offset','implicit'):
        for i in range(2):
            torch.testing.assert_close(together[key][i:i+1],separate[i][key],atol=1e-5,rtol=1e-5)
    altered=previous.clone(); altered[1].add_(100)
    with torch.no_grad(): changed=model(z,x,'VIS',[0,5,15],altered)
    torch.testing.assert_close(changed['score'][0],together['score'][0],atol=1e-5,rtol=1e-5)

def test_model_grid_and_input_contracts():
    import pytest
    _,model,z,x=make()
    with pytest.raises(ValueError,match='dense grid'):
        down(torch.zeros(1,15,4),4)
    with pytest.raises(ValueError,match='non-square'):
        up(torch.zeros(1,8,4),4)
    with pytest.raises(ValueError,match='vision levels'):
        model.fuse(torch.zeros(1,16,model.d),[torch.zeros(1,16,model.foundation.vdim)])
    with pytest.raises(ValueError,match='square'):
        model(z,x[:,:,:64,:], 'VIS',[0,5,15])
    with pytest.raises(ValueError,match='pseudo RGB'):
        model(z,x,'VIS',[0,5,16])

def test_crop_roundtrip():
    a=np.zeros((30,40,16),np.float32); box=np.array([2,3,8,9],np.float32); x,m,y=crop(a,box,64,4,box); assert x.shape==(16,64,64); np.testing.assert_allclose(map_back(y,m),box,atol=1e-5)

def test_mosaic(tmp_path):
    a=np.tile(np.arange(16).reshape(4,4),(3,2)).astype(np.uint8); f=tmp_path/'a.png'; from PIL import Image; Image.fromarray(a).save(f)
    x=read_cube(f,dict(layout='mosaic',mosaic_size=4,mosaic_order=list(range(15)),bands=15,divisor=15)); assert x.shape==(3,2,15); np.testing.assert_allclose(x[0,0],np.arange(15)/15,atol=1e-6)

def test_dassp_uint16_mosaic_quantization(tmp_path):
    from PIL import Image
    rng=np.random.default_rng(4)
    mosaic=rng.integers(0,1025,size=(24,32),dtype=np.uint16)
    path=tmp_path/'mosaic.png'; Image.fromarray(mosaic).save(path)
    cube=np.stack([mosaic[i//4::4,i%4::4] for i in range(16)],axis=-1)
    low=cube.min((0,1),keepdims=True); high=cube.max((0,1),keepdims=True)
    upstream=((cube-low)/(high-low+1e-6)*255).astype(np.uint8).astype(np.float32)/255
    got=read_cube(path,dict(layout='mosaic',mosaic_size=4,mosaic_order=list(range(16)),
                            bands=16,divisor=255,normalization='frame_band_minmax_uint8'))
    np.testing.assert_array_equal(got,upstream)

def test_center_supervision_uses_upstream_heatmap_and_predicted_peak():
    gt=torch.tensor([[.2,.2,.4,.4]])
    score=torch.full((1,1,8,8),.1)
    score[0,0,1,1]=.9  # Deliberately away from the GT center.
    size=torch.full((1,2,8,8),.25,requires_grad=True)
    offset=torch.full((1,2,8,8),.5,requires_grad=True)
    out=dict(score=score,size=size,offset=offset)
    expected_target=generate_heatmap(gt[None],patch_size=128,stride=16)[0][:,None]
    # Moving the predicted peak changes box loss; focal stays identical.
    focal=FocalLoss()(score,expected_target)
    loss=tracking_loss(out,gt)
    assert loss>focal
    loss.backward()
    active=size.grad.abs().sum(1)[0].nonzero().tolist()
    assert active==[[1,1]]
    assert offset.grad.abs().sum(1)[0].nonzero().tolist()==[[1,1]]

def test_center_supervision_prefers_official_head_box():
    gt=torch.tensor([[.25,.25,.5,.5]])
    score=torch.full((1,1,8,8),.1); score[0,0,4,4]=.9
    size=torch.full((1,2,8,8),.1)
    offset=torch.zeros((1,2,8,8))
    box=torch.tensor([[[.5,.5,.5,.5]]],requires_grad=True)
    out=dict(score=score,size=size,offset=offset,pred_boxes=box)
    target=generate_heatmap(gt[None],patch_size=128,stride=16)[0][:,None]
    loss=tracking_loss(out,gt)
    torch.testing.assert_close(loss,FocalLoss()(score,target))
    loss.backward()
    assert box.grad is not None

def test_strict_loader(tmp_path):
    from safetensors.torch import save_file
    from torch import nn
    m=nn.Linear(2,3); save_file({'model.visual.weight':torch.ones_like(m.weight),'model.visual.bias':torch.zeros_like(m.bias)},str(tmp_path/'model.safetensors')); load_prefix(m,tmp_path,'model.visual.'); assert m.weight.sum()==6
    import pytest
    with pytest.raises(RuntimeError): load_prefix(m,tmp_path,'wrong.')

def make():
    c=read_cfg('configs/smoke.yaml'); torch.manual_seed(4); m=TrackerNet(c); z=torch.rand(1,16,64,64); x=torch.rand(1,16,96,96); return c,m,z,x

def test_gradient_and_frozen():
    c,m,z,x=make(); m.train(); prev=None
    for _ in range(2):
        o=m(z,x,'VIS',[0,5,15],prev); tracking_loss(o,torch.tensor([[.3,.3,.3,.3]])).backward(); prev=o['implicit'].detach()
    for name in ['views','fusion','condition','history','context_out','implicit_out','key','rel_query','rel_value']:
        assert any(p.grad is not None and p.grad.abs().max()>0 for p in getattr(m,name).parameters()),name
    assert m.query.grad.abs().max()>0; assert all(p.grad is None for p in m.foundation.parameters())
    old=m.query.detach().clone(); opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001); frozen=next(m.foundation.parameters()).detach().clone(); opt.step(); assert not torch.equal(old,m.query); assert torch.equal(frozen,next(m.foundation.parameters()))

def test_causal_and_history():
    _,m,z,x=make(); m.eval()
    with torch.no_grad():
        def seq(last):
            p=None; outs=[]
            for a in [x,x*.9,last]:
                o=m(z,a,'VIS',[0,5,15],p); p=o['implicit']; outs.append(o['score'])
            return outs
        a=seq(x); b=seq(1-x); torch.testing.assert_close(a[0],b[0]); torch.testing.assert_close(a[1],b[1]);
        o=m(z,x,'VIS',[0,5,15]); other=m(z,x,'VIS',[0,5,15],o['implicit']); assert not torch.equal(o['score'],other['score'])

def test_packed_and_domains():
    c,m,z,x=make()
    for d,n in c['model']['domains'].items():
        a=torch.rand(1,n+3,64,64); b=torch.rand(1,n+3,96,96); o=m(a,b,d,[0,1,2]); assert o['implicit'].shape==(1,4,32); assert torch.isfinite(o['score']).all()

def test_metrics():
    a=np.array([[0,0,4,4]],np.float32); r=metrics(a,a,np.array([True])); assert r['auc']==1. and r['dp20']==1.
    assert len(r['precision']) == 51 and r['precision'][0] == 1.0
    shifted = metrics(a + np.array([[20, 0, 0, 0]], np.float32), a, np.array([True]))
    assert shifted['precision'][19] == 0.0 and shifted['precision'][20] == 1.0

def test_online_reset():
    c,m,z,x=make(); t=OnlineTracker(m,c,torch.device('cpu')); r=dict(domain='VIS',rgb_indices=[0,5,15]); im=np.ones((70,80,16),np.float32)*.5; b=[10,10,12,12]; t.initialize(im,b,r); first=t.track(im); assert t.p is not None; t.initialize(im,b,r); assert t.p is None; np.testing.assert_allclose(first,t.track(im))
