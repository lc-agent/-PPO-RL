"""The supplied Revo3 geometry and 21 independent position drives."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco

DATA = Path(__file__).resolve().parent / "data"
FINGERS = ("thumb", "index", "middle", "ring", "little")
ROOT_POS = (0.0, 0.0, 0.5)
ROOT_ROT = (0.7071067811865476, 0.0, -0.7071067811865476, 0.0)


def simulation_defaults():
  return json.loads((DATA / "simulation_defaults.json").read_text())


def add_training_collisions(spec, points):
  # Use joint-to-joint capsules for RL contact, as the Wuji task also does.
  # The original CAD visuals, kinematics and URDF inertias are preserved.
  for geom in list(spec.geoms):
    if geom.group == 3:
      spec.delete(geom)
  common = dict(
    group=3,
    friction=[1.0, 0.005, 0.0001],
    solref=[0.015, 1.0],
    solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
  )
  palm = spec.body("right_palm_link")
  palm.mocap = True
  palm.add_geom(
    name="right_palm_collision",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=[0.004, 0, 0.055],
    size=[0.016, 0.043, 0.045],
    **common,
  )
  for i, finger in enumerate(FINGERS, 1):
    start = 0 if i == 1 else 1
    for part in range(start, 5):
      body = spec.body(f"right_finger{i}_link{part}")
      end = (
        list(spec.body(f"right_finger{i}_link{part + 1}").pos)
        if part < 4
        else ([0, 0.033, 0] if i == 1 else [0, 0, 0.031])
      )
      radius = 0.008 if part < 2 else 0.0065
      body.add_geom(
        name=f"right_finger{i}_link{part}_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, *end],
        size=[radius, 0, 0],
        **common,
      )
    point = points["points"][finger]
    normal = point["surface_normal_dip"]
    center = [p - 0.006 * n for p, n in zip(point["xyz_m"], normal, strict=False)]
    spec.body(f"right_finger{i}_link4").add_geom(
      name=f"right_finger{i}_tip_sensor_col",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      pos=center,
      size=[0.006, 0, 0],
      **common,
    )
  # The thumb CMR drive is housed inside the palm: avoid a proxy self-contact
  # at that mechanical interface; distal thumb/palm contacts remain enabled.
  for name in (
    "right_finger1_link0",
    "right_finger1_link1",
    "right_finger1_link2",
    *(f"right_finger{i}_link1" for i in range(2, 6)),
  ):
    spec.add_exclude(bodyname1="right_palm_link", bodyname2=name)
  spec.add_exclude(bodyname1="right_finger1_link0", bodyname2="right_finger1_link2")


def get_revo3_spec():
  config = simulation_defaults()
  spec = mujoco.MjSpec.from_file(str(DATA / "mjcf/revo3_right.xml"))
  assets = {}
  for mesh in (*spec.meshes, *spec.textures):
    source = (DATA / "mjcf" / mesh.file).resolve()
    mesh.file = source.relative_to(DATA).as_posix()
    assets[mesh.file] = source.read_bytes()
  spec.assets = assets
  spec.modelfiledir = ""
  points = json.loads((DATA / "calibration/pad_tips_v2.json").read_text())["hands"][
    "right"
  ]
  actual_hash = hashlib.sha256(
    (DATA / "description/urdf/revo3_right.urdf").read_bytes()
  ).hexdigest()
  if actual_hash != points["model_sha256"]:
    raise ValueError("Revo3 fingertip calibration does not match the source URDF")
  add_training_collisions(spec, points)
  for i, finger in enumerate(FINGERS, 1):
    spec.body(f"right_finger{i}_link4").add_site(
      name=f"right_finger{i}_tip",
      pos=points["points"][finger]["xyz_m"],
      group=4,
      size=[0.003, 0.003, 0.003],
      rgba=[1, 0.3, 0.1, 1],
    )
  spec.body("right_palm_link").add_site(
    name="right_wrist_tag", pos=[0.016, 0, 0.055], group=4
  )
  for joint in spec.joints:
    actuator = spec.add_actuator(
      name=f"{joint.name}_actuator",
      target=joint.name,
      trntype=mujoco.mjtTrn.mjTRN_JOINT,
      ctrllimited=True,
      ctrlrange=joint.range,
      forcelimited=True,
      forcerange=[-config["effort_limit_Nm"], config["effort_limit_Nm"]],
    )
    actuator.set_to_position(kp=config["kp_Nm_per_rad"], kv=config["kd_Nm_s_per_rad"])
  if len(spec.joints) != 21:
    raise ValueError("Expected exactly 21 Revo3 hinge joints")
  return spec


def get_revo3_cfg():
  from mjlab.actuator import XmlActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  return EntityCfg(
    spec_fn=get_revo3_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=ROOT_POS,
      rot=ROOT_ROT,
      joint_pos=simulation_defaults()["joint_pos"],
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=("right_.*_joint",)),),
      soft_joint_pos_limit_factor=1.0,
    ),
  )
