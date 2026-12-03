"""Register the user's Revo3 palm manipulation task."""

from dataclasses import fields

from mjlab.tasks.registry import register_mjlab_task

from wuji_mjlab.rl.runner import WujiOnPolicyRunner, WujiOnPolicyRunnerCfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.rsl_rl.ppo import (
  wuji_hand2_reorient_ppo_runner_cfg,
)

from .env_cfgs import revo3_reorient_env_cfg


def revo3_ppo_cfg():
  base = wuji_hand2_reorient_ppo_runner_cfg(
    run_name="Revo3_Reorient", max_iterations=5000
  )
  cfg = WujiOnPolicyRunnerCfg(
    **{field.name: getattr(base, field.name) for field in fields(base) if field.init},
    checkpoint_keep_last=1,
  )
  cfg.experiment_name = "revo3_reorient"
  cfg.logger = "tensorboard"
  cfg.upload_model = False
  cfg.save_interval = 100
  cfg.num_steps_per_env = 100
  cfg.algorithm.gamma = 0.996
  return cfg


register_mjlab_task(
  task_id="Revo3_Reorient",
  env_cfg=revo3_reorient_env_cfg(),
  play_env_cfg=revo3_reorient_env_cfg(play=True),
  rl_cfg=revo3_ppo_cfg(),
  runner_cls=WujiOnPolicyRunner,
)
