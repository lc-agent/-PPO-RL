#!/usr/bin/env bash
# Resume the latest saved Revo3 policy; preserve the original 25000-round budget.
set -eo pipefail
revo3_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$revo3_project_dir/local/braincorl/activate.sh"
export REVO3_TOTAL_ITERATIONS="${REVO3_TOTAL_ITERATIONS:-25000}"
revo3_resume_info="$(python - <<'PY'
import os
from pathlib import Path
import re
import torch
root = Path('logs/rsl_rl/revo3_reorient')
paths = [p for p in root.glob('*/model_*.pt') if re.fullmatch(r'model_\d+\.pt', p.name)]
if not paths:
    raise SystemExit('No Revo3 checkpoint found; the training was not started.')
path = max(paths, key=lambda p: p.stat().st_mtime_ns)
saved = torch.load(path, map_location='cpu', weights_only=False)
remaining = int(os.environ['REVO3_TOTAL_ITERATIONS']) - int(saved['iter'])
if remaining <= 0:
    raise SystemExit('The requested total iteration budget has already been reached.')
print(path.parent.name)
print(path.name)
print(remaining)
PY
)"
mapfile -t revo3_resume_fields <<< "$revo3_resume_info"
printf 'Resume: %s/%s; additional iterations: %s; save every 100, keep latest 1.\n' \
  "${revo3_resume_fields[0]}" "${revo3_resume_fields[1]}" "${revo3_resume_fields[2]}"
exec bash "$revo3_project_dir/scripts/train/train_revo3_2gpu.sh" \
  --gpu-ids "${REVO3_GPU_IDS:-[4,5]}" \
  --agent.resume True \
  --agent.load-run "${revo3_resume_fields[0]}" \
  --agent.load-checkpoint "${revo3_resume_fields[1]}" \
  --remove-resume-source True \
  "env.scene.num_envs=${REVO3_ENVS_PER_GPU:-4096}" \
  "agent.max_iterations=${revo3_resume_fields[2]}" \
  agent.save_interval=100 \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_resume \
  "$@"
