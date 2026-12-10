#!/usr/bin/env bash
set -euo pipefail

cd /data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=.
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
RUN=output/HOT2023_QwenHSTrack_clean_init
TEST=output/HOT2023_QwenHSTrack_clean_init_test
mkdir -p "$RUN" "$TEST"
printf 'training_started %s\n' "$(date -Is)" > "$RUN/pipeline_status.txt"
trap 'printf "failed %s\n" "$(date -Is)" >> "$RUN/pipeline_status.txt"' ERR

"$PY" run.py train --config configs/hot2023_full.yaml \
  --manifest manifests/hot2023_train.json --out "$RUN" \
  --checkpoint "$RUN/latest.pt" --device cuda > "$RUN/train_resume.log" 2>&1
test -s "$RUN/final.pt"
printf 'training_complete %s\n' "$(date -Is)" >> "$RUN/pipeline_status.txt"

"$PY" run.py test --config configs/hot2023_full.yaml \
  --manifest manifests/hot2023_test.json \
  --checkpoint "$RUN/final.pt" --out "$TEST" --device cuda \
  > "$TEST/test.log" 2>&1
test -s "$TEST/metrics.json"
printf 'test_complete %s\n' "$(date -Is)" >> "$RUN/pipeline_status.txt"
