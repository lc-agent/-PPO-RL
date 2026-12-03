#!/usr/bin/env bash
# Server launcher for the validated Revo3 4/5 two-GPU configuration.
set -eo pipefail
revo3_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$revo3_project_dir/local/braincorl/activate.sh"

revo3_nccl_library="$revo3_project_dir/local/braincorl/nccl-2.27.3/nvidia/nccl/lib/libnccl.so.2"
if [ ! -f "$revo3_nccl_library" ]; then
  printf 'Missing Revo3 NCCL runtime: %s\nSee docs/revo3_training_zh.md.\n' "$revo3_nccl_library" >&2
  exit 1
fi
export LD_PRELOAD="$revo3_nccl_library${LD_PRELOAD:+:$LD_PRELOAD}"
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

exec python "$revo3_project_dir/scripts/train/train_rsl_rl.py" \
  --task Revo3_Reorient \
  --gpu-ids "[4,5]" \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --live-viewer True \
  --live-port 18881 \
  env.scene.num_envs=4096 \
  agent.num_steps_per_env=100 \
  agent.algorithm.num_mini_batches=16 \
  agent.max_iterations=5000 \
  agent.save_interval=100 \
  agent.checkpoint_keep_last=1 \
  agent.run_name=revo3_2gpu_8192 \
  "$@"
