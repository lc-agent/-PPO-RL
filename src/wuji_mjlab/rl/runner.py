# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Wuji-specific extension of mjlab's on-policy runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg

from wuji_mjlab.utils.checkpoint_io import atomic_checkpoint, prune_checkpoints


@dataclass
class WujiOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
  checkpoint_keep_last: int = 0
  """Numbered checkpoints to retain in this run; 0 keeps all of them."""


class WujiOnPolicyRunner(MjlabOnPolicyRunner):
  def __init__(
    self,
    env,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    keep_last = train_cfg.get("checkpoint_keep_last", 0)
    if not isinstance(keep_last, int) or keep_last < 0:
      raise ValueError("checkpoint_keep_last must be a non-negative integer")
    env.unwrapped.max_common_steps = (
      train_cfg["max_iterations"] * train_cfg["num_steps_per_env"]
    )
    # mjlab serializes its logger setting as a string, while rsl-rl's plugin
    # resolver requires a class_name mapping. Rewrite it here rather than
    # duplicating mjlab's runner configuration dataclass.
    if log_dir is not None and train_cfg.get("logger") == "wandb":
      from wuji_mjlab.rl.log_writer import require_wandb_project

      train_cfg["wandb_project"] = require_wandb_project()
      train_cfg["logger"] = {
        "class_name": "wuji_mjlab.rl.log_writer:WujiWandbLogWriter",
        "project_name": train_cfg["wandb_project"],
      }
    super().__init__(env, train_cfg, log_dir, device)

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    self._final_iteration = (
      self.current_learning_iteration + num_learning_iterations - 1
    )
    # max_iterations is the additional budget on resume. Keep the time-based
    # disturbance curriculum tied to the resulting total training horizon.
    self.env.unwrapped.max_common_steps = (
      self.current_learning_iteration + num_learning_iterations
    ) * self.cfg["num_steps_per_env"]
    super().learn(num_learning_iterations, init_at_random_ep_len)

  def save(self, path: str, infos=None) -> None:
    env = self.env.unwrapped
    infos = dict(infos or {})
    infos["wuji_training_state"] = {
      "max_common_steps": env.max_common_steps,
      "curriculum": {
        name: float(getattr(env, name))
        for name in ("_reorient_success_curriculum", "_adaptive_episode_curriculum")
        if hasattr(env, name)
      },
    }
    original = self.cfg.get("upload_model")
    upload = self.should_upload_artifact()
    # Publish the final name before an uploader or viewer can read it.
    self.cfg["upload_model"] = False
    try:
      atomic_checkpoint(
        path,
        lambda temporary: super(WujiOnPolicyRunner, self).save(str(temporary), infos),
      )
    finally:
      self.cfg["upload_model"] = original
    removed = prune_checkpoints(
      Path(path).parent, self.cfg.get("checkpoint_keep_last", 0)
    )
    if removed:
      print(
        f"[CHECKPOINT] Saved {Path(path).name}; removed {len(removed)} older checkpoint(s).",
        flush=True,
      )
    if upload:
      self.logger.save_model(path, self.current_learning_iteration)

  def load(self, path: str, load_cfg=None, strict=True, map_location=None):
    infos = super().load(path, load_cfg, strict, map_location)
    state = (infos or {}).get("wuji_training_state")
    # Older checkpoints only stored common_step_counter. An explicit sidecar
    # lets a paused run carry forward its last logged curriculum values.
    sidecar = Path(path).parent / "params" / "resume_state.json"
    if state is None and sidecar.is_file():
      legacy = json.loads(sidecar.read_text())
      if legacy.get("source_checkpoint") == Path(path).name:
        state = legacy
    if state:
      env = self.env.unwrapped
      env.max_common_steps = int(state["max_common_steps"])
      for name in ("_reorient_success_curriculum", "_adaptive_episode_curriculum"):
        if name in state.get("curriculum", {}):
          setattr(env, name, float(state["curriculum"][name]))
    return infos

  def should_upload_artifact(self) -> bool:
    """Whether the current iteration is eligible for a W&B artifact upload.

    ``>=`` prevents an upstream counter increment before the final save from
    silently suppressing the terminal artifact. Subclasses that emit their own
    artifacts should gate ``self.logger.save_model`` with this predicate.
    """
    if not self.cfg.get("upload_model"):
      return False
    final = getattr(self, "_final_iteration", None)
    if final is None:
      return False
    return self.current_learning_iteration >= final
