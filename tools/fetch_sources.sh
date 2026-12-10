#!/usr/bin/env bash
set -euo pipefail
mkdir -p external weights
for pair in 'DaSSP-Net https://github.com/hscv/DaSSP-Net.git' 'ODTrack https://github.com/GXNU-ZhongLab/ODTrack.git' 'Qwen3-VL https://github.com/QwenLM/Qwen3-VL.git'; do
  read -r name url <<< "$pair"
  if [[ ! -d external/$name/.git ]]; then git clone "$url" "external/$name"; fi
  git -C "external/$name" rev-parse HEAD
done
if [[ ! -d external/transformers/.git ]]; then git clone --depth 1 --branch v4.57.3 https://github.com/huggingface/transformers.git external/transformers; fi
for name in DaSSP-Net ODTrack Qwen3-VL transformers; do printf '%s ' "$name"; git -C "external/$name" rev-parse HEAD; done > external/commits.txt
printf 'Download matching DaSSP checkpoint from official README. Inspect upstream license and environment.\n'
printf 'Qwen: hf download Qwen/Qwen3-VL-2B-Instruct --local-dir weights/Qwen3-VL-2B-Instruct\n'
