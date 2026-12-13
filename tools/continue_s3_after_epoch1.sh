#!/usr/bin/env bash
# Resume training independently of checkpoint evaluation on the same GPU.
set -euo pipefail

cd /data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack
RUN=output/HOT2023_QwenHSTrack_S3_B8
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
STATUS="$RUN/gate_status.txt"
export PYTHONPATH=.
exec 9>"$RUN/.epoch1_gate.lock"
flock -n 9 || { echo 'Another S3 continuation launcher is running' >&2; exit 1; }

"$PY" - <<'PY'
import json
from pathlib import Path
from qhst.training.checkpoint import sha256_file

run = Path('output/HOT2023_QwenHSTrack_S3_B8')
latest = run / 'latest.pt'
matches = [path for path in (run / 'checkpoints').glob('QwenHSTrack_ep????.pth.tar')
           if path.samefile(latest)]
assert len(matches) == 1, 'latest.pt must be linked to one immutable epoch checkpoint'
checkpoint = matches[0]
ready = json.loads(Path(str(checkpoint) + '.ready').read_text())
assert ready['epoch'] == int(checkpoint.stem.split('ep')[-1].split('.')[0])
assert ready['checkpoint'] == checkpoint.name
assert ready['size_bytes'] == checkpoint.stat().st_size
assert ready['sha256'] == sha256_file(checkpoint)
assert not (run / 'training_complete.json').exists()
PY

if tmux has-session -t qhst_hot2023_s3_train 2>/dev/null; then
  printf 'duplicate_train_session %s\n' "$(date -Is)" >> "$STATUS"
  exit 1
fi
if ! tmux has-session -t qhst_hot2023_s3_test 2>/dev/null; then
  tmux new-session -d -s qhst_hot2023_s3_test 'bash tools/watch_hot2023_s3.sh 2'
  printf 'independent_watcher_queued %s\n' "$(date -Is)" >> "$STATUS"
fi
tmux new-session -d -s qhst_hot2023_s3_train 'bash tools/train_hot2023_s3.sh --resume'
printf 'resumed_training_without_test_gate %s\n' "$(date -Is)" >> "$STATUS"
