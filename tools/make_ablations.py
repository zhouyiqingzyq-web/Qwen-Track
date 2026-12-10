"""Generate or verify the experiment ablation configurations."""

import argparse
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "A0_dassp": dict(vision=False, context=False, propagate=False),
    "A1_dassp_implicit": dict(vision=False, context=False, propagate=True),
    "A2_vision": dict(vision=True, context=False, propagate=False),
    "A3_context": dict(vision=True, context=True, propagate=False, spectral_condition=False),
    "A4_spectral_context": dict(vision=True, context=True, propagate=False, spectral_condition=True),
    "A5_full": {},
    "A6_no_deepstack": dict(deepstack=False),
    "A7_random_frozen": {},
    "A8_random_trainable": {},
    "A9_native_condition": dict(spectral_condition_source="native"),
}


def generated(base):
    for name, changes in VARIANTS.items():
        cfg = copy.deepcopy(base)
        cfg["model"].update(changes)
        if name.startswith(("A7", "A8")):
            cfg["model"]["qwen"]["decoder_init"] = "random"
            cfg["model"]["qwen"]["train_decoder"] = name == "A8_random_trainable"
        yield name, cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "configs/hot.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "configs/ablations")
    parser.add_argument("--check", action="store_true", help="Verify existing files without writing")
    args = parser.parse_args(argv)
    base = yaml.safe_load(args.base.read_text())
    if not isinstance(base, dict) or not isinstance(base.get("model"), dict):
        raise ValueError("Base config must contain model mapping")
    if args.check and not args.out.is_dir():
        raise FileNotFoundError(args.out)
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, cfg in generated(base):
        destination = args.out / f"{name}.yaml"
        if args.check:
            if not destination.is_file() or yaml.safe_load(destination.read_text()) != cfg:
                raise ValueError(f"Ablation config missing or stale: {destination}")
        else:
            content = yaml.safe_dump(cfg, sort_keys=False)
            if not destination.exists() or destination.read_text() != content:
                destination.write_text(content)
    print(f"{len(VARIANTS)} ablation configs {'verified' if args.check else 'generated'} in {args.out}")


if __name__ == "__main__":
    main()
