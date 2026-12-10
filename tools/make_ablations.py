import copy,yaml
from pathlib import Path
base=yaml.safe_load(Path('configs/hot.yaml').read_text())
variants={'A0_dassp':dict(vision=False,context=False,propagate=False),'A1_dassp_implicit':dict(vision=False,context=False,propagate=True),'A2_vision':dict(vision=True,context=False,propagate=False),'A3_context':dict(vision=True,context=True,propagate=False,spectral_condition=False),'A4_spectral_context':dict(vision=True,context=True,propagate=False,spectral_condition=True),'A5_full':dict(),'A6_no_deepstack':dict(deepstack=False),'A7_random_frozen':dict(),'A8_random_trainable':dict()}
for name,changes in variants.items():
    c=copy.deepcopy(base); c['model'].update(changes)
    if name.startswith(('A7','A8')): c['model']['qwen']['decoder_init']='random'; c['model']['qwen']['train_decoder']=name.startswith('A8')
    out=Path('configs/ablations')/(name+'.yaml'); out.parent.mkdir(exist_ok=True); out.write_text(yaml.safe_dump(c,sort_keys=False))
