# SPDX-License-Identifier: Apache-2.0
"""Viser playback that follows a local training run on the simulation thread."""

from __future__ import annotations

import copy
import html
import json
import time
from collections import deque
from pathlib import Path

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_runner_cls
from mjlab.viewer import ViserPlayViewer
from mjlab.viewer.base import ViewerAction
from mjlab.viewer.viser.viewer import CheckpointManager

from .checkpoint_watch import CheckpointCatalog


class TrainingViewer(ViserPlayViewer):
  def __init__(
    self,
    env,
    agent_cfg: dict,
    task_id: str,
    catalog: CheckpointCatalog,
    server,
    banner,
    *,
    poll_interval: float = 2.0,
    max_seconds: float | None = None,
  ):
    self.catalog = catalog
    self.agent_cfg = agent_cfg
    self.task_id = task_id
    self.poll_interval = poll_interval
    self.max_seconds = max_seconds
    self.banner = banner
    self.started = time.monotonic()
    self.next_poll = 0.0
    self.reload_error = ""
    self.history: deque[str] = deque(maxlen=32)
    self._available: list[Path] = []
    manager = CheckpointManager(
      current_name="Waiting for checkpoint",
      fetch_available=self._entries,
      load_checkpoint=self._load_policy,
    )
    # A zero policy keeps the UI responsive while the first model is being saved.
    import torch

    def zero_policy(obs):
      del obs
      return torch.zeros(env.unwrapped.action_space.shape, device=env.device)

    super().__init__(
      env, zero_policy, frame_rate=30, viser_server=server, checkpoint_manager=manager
    )

  def setup(self):
    super().setup()
    self.pause()
    self.follow = self._server.gui.add_checkbox("自动跟随最新模型", initial_value=True)
    self._publish("waiting")

  def _entries(self):
    entries = [
      (path.name, f"iteration {path.stem.removeprefix('model_')}")
      for path in self._available
    ]
    if self.history and self._ckpt_mgr.current_name not in {
      name for name, _ in entries
    }:
      entries.insert(0, (self._ckpt_mgr.current_name, "loaded; file removed"))
    return entries

  def _load_policy(self, name: str):
    path = next(path for path in self._available if path.name == name)
    # Construct a replacement first: a failed/partial load leaves the old policy intact.
    runner_cls = load_runner_cls(self.task_id) or MjlabOnPolicyRunner
    runner = runner_cls(self.env, copy.deepcopy(self.agent_cfg), device=self.env.device)
    runner.load(
      str(path), load_cfg={"actor": True}, strict=True, map_location=self.env.device
    )
    policy = runner.get_inference_policy(device=self.env.device)
    self.reload_error = ""
    self.history.append(name)
    print(f"[LIVE] Loaded {name}", flush=True)
    return policy

  def _handle_custom_action(self, action, payload):
    if action != ViewerAction.FETCH_CHECKPOINT:
      return super()._handle_custom_action(action, payload)
    if not self._available:
      return True
    try:
      if not self.history:
        # The placeholder in the initial dropdown is not a real checkpoint.
        name = self._available[-1].name
        self.policy = self._load_policy(name)
        self._ckpt_mgr.current_name = name
        self.reset_environment()
        self.resume()
        payload = "refresh"
      result = super()._handle_custom_action(action, payload)
      return result
    except Exception as exc:
      self.reload_error = f"{type(exc).__name__}: {exc}"
      print(
        f"[LIVE] Load deferred; retrying next poll: {self.reload_error}", flush=True
      )
      return True

  def _process_actions(self):
    now = time.monotonic()
    poll = now >= self.next_poll
    if poll:
      self.next_poll = now + self.poll_interval
      self._available = self.catalog.ready(now)
      # Do not replace a user's selection unless automatic following is enabled.
      if self._available:
        payload = "latest" if self.follow.value or not self.history else "refresh"
        self.request_action("FETCH_CHECKPOINT", payload)
    super()._process_actions()
    if poll:
      self._publish("running" if self.history else "waiting")

  def _publish(self, state: str):
    current = self._ckpt_mgr.current_name
    message = f"**当前模型：** {html.escape(current)}  \n**训练目录：** `{self.catalog.directory.name}`"
    if not self.history:
      message += "  \n等待训练保存第一个模型，页面会自动更新。"
    if self.reload_error:
      message += f"  \n暂未切换：{html.escape(self.reload_error)}"
    self.banner.content = message
    data = {
      "state": state,
      "checkpoint": current,
      "loaded_checkpoints": list(self.history),
      "error": self.reload_error,
      "follow_latest": self.follow.value,
      "simulation_steps": self._step_count,
      "viewer_error": self._last_error,
      "port": self._server.get_port(),
    }
    path = self.catalog.directory / "viewer-status.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)

  def is_running(self):
    return (
      self.max_seconds is None or time.monotonic() - self.started < self.max_seconds
    )

  def close(self):
    self._publish("stopped")
    super().close()
