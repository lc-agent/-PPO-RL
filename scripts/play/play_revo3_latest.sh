#!/usr/bin/env bash
# Replay the most recently saved Revo3 policy using its saved environment config.
set -eo pipefail
revo3_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$revo3_project_dir/local/braincorl/activate.sh"
revo3_run_dir="$(python - <<'PY'
from pathlib import Path
import os
import re
if os.environ.get('REVO3_RUN_DIR'):
    run = Path(os.environ['REVO3_RUN_DIR']).resolve()
    paths = list(run.glob('model_*.pt'))
else:
    root = Path('logs/rsl_rl/revo3_reorient')
    paths = list(root.glob('*/model_*.pt'))
paths = [p for p in paths if re.fullmatch(r'model_\d+\.pt', p.name) and p.stat().st_size > 0]
if not paths:
    raise SystemExit('No Revo3 checkpoint found. Check REVO3_RUN_DIR or the training log directory.')
latest = max(paths, key=lambda p: p.stat().st_mtime_ns)
print(latest.parent.resolve())
PY
)"
export CUDA_VISIBLE_DEVICES="${REVO3_PLAY_GPU:-4}"
printf 'Replay run: %s\nPhysical GPU: %s; viewer port: %s\n' \
  "$revo3_run_dir" "$CUDA_VISIBLE_DEVICES" "${REVO3_VIEWER_PORT:-18881}"
exec python "$revo3_project_dir/scripts/play/watch_training.py" \
  --run-dir "$revo3_run_dir" \
  --task Revo3_Reorient \
  --host 127.0.0.1 \
  --port "${REVO3_VIEWER_PORT:-18881}" \
  --num-envs 1 \
  --device cuda:0 \
  "$@"
