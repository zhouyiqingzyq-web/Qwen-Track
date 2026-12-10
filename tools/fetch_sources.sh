#!/usr/bin/env bash
# Optional upstream snapshot; the runnable ViPT/DaSSP subset is already bundled in lib/.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != "--clone" ]]; then
  printf 'Bundled source: %s/lib/models/vipt and %s/lib/config/vipt\n' "$root" "$root"
  printf 'Optional upstream clones are disabled by default. Use --clone to fetch snapshots.\n'
  exit 0
fi
if [[ "$#" -ne 1 ]]; then
  printf 'Usage: %s [--clone]\n' "$0" >&2
  exit 2
fi
mkdir -p "$root/external"
for pair in 'DaSSP-Net https://github.com/hscv/DaSSP-Net.git' 'ODTrack https://github.com/GXNU-ZhongLab/ODTrack.git' 'Qwen3-VL https://github.com/QwenLM/Qwen3-VL.git'; do
  read -r name url <<< "$pair"
  if [[ ! -d "$root/external/$name/.git" ]]; then git clone "$url" "$root/external/$name"; fi
done
if [[ ! -d "$root/external/transformers/.git" ]]; then
  git clone --depth 1 --branch v4.57.3 https://github.com/huggingface/transformers.git "$root/external/transformers"
fi
: > "$root/external/commits.txt"
for name in DaSSP-Net ODTrack Qwen3-VL transformers; do
  printf '%s %s\n' "$name" "$(git -C "$root/external/$name" rev-parse HEAD)" >> "$root/external/commits.txt"
done
printf 'Pinned revisions written to %s/external/commits.txt\n' "$root"
