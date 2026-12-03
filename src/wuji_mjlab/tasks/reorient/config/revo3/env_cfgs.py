"""Palm-up, 21-DoF Revo3 cube reorientation at 50 Hz."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from wuji_mjlab.assets.objects.inhand_object.object_cfg import get_inhand_object_cfg
from wuji_mjlab.assets.robots.revo3.revo3_cfg import (
  ROOT_POS,
  ROOT_ROT,
  get_revo3_cfg,
  simulation_defaults,
)
from wuji_mjlab.tasks.reorient.mdp._env_utils import resolve_env_ids
from wuji_mjlab.tasks.reorient.reorient_env_cfg import make_reorient_env_cfg


def reset_revo3_cube(env, env_ids, pos_noise=0.001, angle_noise=0.05):
  ids = resolve_env_ids(env, env_ids)
  if ids.numel() == 0:
    return
  cube = env.scene["object"]
  state = cube.data.default_root_state[ids].clone()
  state[:, :3] += env.scene.env_origins[ids]
  state[:, :3] += (torch.rand(len(ids), 3, device=env.device) * 2 - 1) * pos_noise
  delta = (torch.rand(len(ids), 3, device=env.device) * 2 - 1) * angle_noise
  state[:, 3:7] = quat_mul(quat_from_euler_xyz(*delta.unbind(-1)), state[:, 3:7])
  cube.write_root_link_pose_to_sim(state[:, :7], env_ids=ids)
  cube.write_root_link_velocity_to_sim(torch.zeros_like(state[:, 7:]), env_ids=ids)


def revo3_reorient_env_cfg(play=False, num_envs=512):
  cfg = make_reorient_env_cfg(
    play=play,
    num_envs=num_envs,
    palm_subtree_body="right_palm_link",
    geom_size_dr_geoms=None,
    soft_pad_geoms=("right_palm_collision", "right_finger1_.*_col"),
    tip_collision_geoms=(
      "right_finger[1-5]_link4_col",
      "right_finger[1-5]_tip_sensor_col",
    ),
    tip_contact_body_names=("right_finger[1-5]_link4",),
    distal_finger_object_body_names=("right_finger[1-5]_link[34]",),
    finger_contact_param_geoms=("right_finger[2-5]_.*_col",),
    cage_up_axis=0,
  )
  defaults = simulation_defaults()
  x, y, z = defaults["cube_center_palm_m"]
  cube = get_inhand_object_cfg(defaults["cube_edge_m"])
  cube_rotation = np.empty(4)
  mujoco.mju_mulQuat(
    cube_rotation,
    np.array(ROOT_ROT),
    np.array(defaults.get("cube_rot_palm_wxyz", [1.0, 0, 0, 0])),
  )
  cube.init_state = EntityCfg.InitialStateCfg(
    pos=(ROOT_POS[0] - z, ROOT_POS[1] + y, ROOT_POS[2] + x),
    rot=tuple(float(v) for v in cube_rotation),
  )
  cfg.scene.entities = {"robot": get_revo3_cfg(), "object": cube}
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.integrator = "implicitfast"
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 5.0
  cfg.sim.mujoco.iterations = 15
  cfg.sim.nconmax = 512
  cfg.sim.njmax = 4096
  cfg.sim.contact_sensor_maxmatch = 256
  cfg.decimation = 4
  cfg.episode_length_s = 20.0
  cfg.viewer.body_name = "right_palm_link"
  cfg.viewer.distance = 0.45
  cfg.viewer.azimuth = 90
  cfg.viewer.elevation = -30
  cfg.actions["joint_pos"].ema_alpha = 0.3
  cfg.events["reset_robot_pose"].params["pose_range"] = {}
  cfg.events["reset_robot_joints"].params["position_range"] = {
    "right_.*_joint": (-0.02, 0.02)
  }
  cfg.events["reset_object_pose"].func = reset_revo3_cube
  cfg.events["reset_object_pose"].params = {"pos_noise": 0.001, "angle_noise": 0.05}
  cfg.commands["reorient_command"].success_hold_steps = 13
  cfg.commands["reorient_command"].goal_switch_delay = 50
  cfg.rewards["hold_escalation"].weight = 4.694
  cfg.rewards["cage_escape"].params.update(max_outside_steps=25, max_count=37.5)
  cfg.terminations["cage_drop"].params["max_outside_steps"] = 25
  cfg.observations["critic"].terms["cage_counter"].params["max_outside_steps"] = 25
  if "adaptive_episode" in cfg.curriculum:
    cfg.curriculum["adaptive_episode"].params["target_steps"] = 1000
  # First establish a stable grasp with this new geometry; retain noise, gain,
  # friction and joint randomization but defer large mass/inertia perturbations.
  for name in ("robot_link_mass", "robot_link_inertia", "object_mass", "object_size"):
    cfg.events.pop(name, None)
  if play:
    cfg.scene.num_envs = 1
    cfg.events["reset_robot_joints"].params["position_range"] = {}
    cfg.events["reset_object_pose"].params = {"pos_noise": 0.0, "angle_noise": 0.0}
  return cfg
