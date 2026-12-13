#!/usr/bin/env bash
set -euo pipefail

cd /data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack
RUN=output/HOT2023_QwenHSTrack_S3_B8
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
GPU="${1:-2}"
shift || true
test -s "$RUN/config.yaml" || { echo 'S3 output/config.yaml is missing' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH=.
export MPLCONFIGDIR=/tmp/qhst_matplotlib
mkdir -p "$RUN/logs"
"$PY" -m tools.watch_checkpoints --run "$RUN" \
  --manifest manifests/hot2023_test.json --device cuda \
  --expected-epochs 30 --serial-after-epoch 0 "$@" 2>&1 | tee -a "$RUN/logs/watcher.log"
