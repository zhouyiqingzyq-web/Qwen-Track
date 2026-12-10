"""Build an audited DaSSP all-domain initialization from the original ViPT tar."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize(source, output, report, seed=17):
    from lib.config.vipt.config import cfg as dc, update_config_from_file
    from lib.models.vipt import build_viptrack

    root = Path(__file__).resolve().parents[1]
    update_config_from_file(str(root / "lib/config/vipt/deep_all.yaml"))
    torch.manual_seed(seed)
    net = build_viptrack(dc, training=False)
    current = net.state_dict()
    source_state = torch.load(source, map_location="cpu", weights_only=True)["net"]
    shared = sorted(set(current) & set(source_state))
    incompatible = {name: {"current": list(current[name].shape),
                           "source": list(source_state[name].shape)}
                    for name in shared if current[name].shape != source_state[name].shape}
    if incompatible:
        raise ValueError(f"ViPT shapes differ: {list(incompatible)[:8]}")
    inherited = sorted(shared)
    new = sorted(set(current) - set(source_state))
    obsolete = sorted(set(source_state) - set(current))
    if not new or not all(name.startswith(("backbone.patch_embed_prompt_hsi.",
                                          "backbone.prompt_hsi_blocks_new.",
                                          "backbone.prompt_hsi_norms_new.")) for name in new):
        raise ValueError(f"Unexpected newly initialized DaSSP parameters: {new[:12]}")
    required = ["backbone.patch_embed.proj.weight", "backbone.pos_embed_z",
                "backbone.pos_embed_x", "backbone.blocks.0.attn.qkv.weight",
                "backbone.blocks.11.mlp.fc2.weight", "box_head.conv1_ctr.0.weight"]
    if any(name not in inherited for name in required):
        raise ValueError(f"Missing essential ViPT backbone/head weights: {set(required) - set(inherited)}")
    assembled = {name: source_state[name] if name in source_state else value
                 for name, value in current.items()}
    net.load_state_dict(assembled, strict=True)
    audit = {
        "source": str(Path(source).resolve()), "source_sha256": sha256(source),
        "bundled_config": "lib/config/vipt/deep_all.yaml", "seed_for_new_hsi_parameters": seed,
        "source_count": len(source_state), "current_count": len(current),
        "inherited": {name: list(assembled[name].shape) for name in inherited},
        "new_random_trainable": {name: list(assembled[name].shape) for name in new},
        "source_only_incompatible_architecture": {name: list(source_state[name].shape) for name in obsolete},
        "shape_incompatible": incompatible,
        "freeze_policy": "Inherited DaSSP backbone frozen; new HSI prompt/patch and inherited CENTER Head trainable",
    }
    output, report = Path(output), Path(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net": assembled, "provenance": {"source_sha256": audit["source_sha256"],
                                             "source": audit["source"], "seed": seed}}, output)
    report.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"source_sha256": audit["source_sha256"], "inherited": len(inherited),
                      "new_hsi": len(new), "source_only": len(obsolete),
                      "output": str(output), "output_sha256": sha256(output)}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    initialize(args.source, args.out, args.report, args.seed)
