#!/usr/bin/env bash
set -euo pipefail

cd /data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack
RUN=output/HOT2023_QwenHSTrack_S3_B8
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p "$RUN/logs"
exec 9>"$RUN/.train.lock"
flock -n 9 || { echo 'Another S3 trainer already owns this output directory' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=.
export MPLCONFIGDIR=/tmp/qhst_matplotlib

EXTRA=()
if [[ "${1:-}" == '--resume' ]]; then
  test -s "$RUN/latest.pt" || { echo 'No S3 latest.pt to resume' >&2; exit 1; }
  EXTRA+=(--checkpoint "$RUN/latest.pt")
  shift
fi
if [[ "${1:-}" == '--stop-after-epoch' ]]; then
  EXTRA+=(--stop-after-epoch "${2:?epoch required}")
  shift 2
fi
if [[ "$#" -ne 0 ]]; then
  echo 'Usage: bash tools/train_hot2023_s3.sh [--resume] [--stop-after-epoch N]' >&2
  exit 2
fi
"$PY" run.py train --config configs/hot2023_s3_b8.yaml \
  --manifest manifests/hot2023_train.json --out "$RUN" --device cuda \
  "${EXTRA[@]}" 2>&1 | tee -a "$RUN/logs/console.log"
