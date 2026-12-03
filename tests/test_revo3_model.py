"""URDF fidelity and physical grasp checks for the 21-DoF Revo3 task."""
import json
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from wuji_mjlab.assets.robots.revo3.revo3_cfg import DATA, ROOT_POS, ROOT_ROT, get_revo3_spec, simulation_defaults


class Revo3ModelTests(unittest.TestCase):
  def test_joint_limits_actuation_and_urdf_mass_are_preserved(self):
    model = get_revo3_spec().compile()
    urdf = ET.parse(DATA / "description/urdf/revo3_right.urdf").getroot()
    joints = {j.get("name"): j for j in urdf.findall("joint") if j.get("type") == "revolute"}
    self.assertEqual((model.nq, model.nv, model.nu), (21, 21, 21))
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], np.arange(21))
    for i in range(model.njnt):
      joint = joints[model.joint(i).name]
      expected = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
      np.testing.assert_allclose(model.jnt_range[i], expected, atol=1e-12)
    mass = sum(float(link.find("inertial/mass").get("value")) for link in urdf.findall("link") if link.find("inertial/mass") is not None)
    self.assertAlmostEqual(float(model.body_mass.sum()), mass, places=8)
    self.assertTrue(np.all(model.actuator_forcerange[:, 1] > 0))

  def test_pad_forward_kinematics_matches_original_urdf(self):
    model = get_revo3_spec().compile()
    data = mujoco.MjData(model)
    values = simulation_defaults()["joint_pos"]
    for i in range(model.njnt):
      data.qpos[model.jnt_qposadr[i]] = values[model.joint(i).name]
    mujoco.mj_forward(model, data)
    tree = ET.parse(DATA / "description/urdf/revo3_right.urdf").getroot()
    poses = {"world": np.eye(4)}
    pending = list(tree.findall("joint"))
    while pending:
      for joint in list(pending):
        parent = joint.find("parent").get("link")
        if parent not in poses:
          continue
        frame = np.eye(4)
        origin = joint.find("origin")
        if origin is not None:
          frame[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
          frame[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        if joint.get("type") != "fixed":
          axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
          axis /= np.linalg.norm(axis)
          frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis*values[joint.get("name")]).as_matrix()
        poses[joint.find("child").get("link")] = poses[parent] @ frame
        pending.remove(joint)
    pads = json.loads((DATA / "calibration/pad_tips_v2.json").read_text())["hands"]["right"]["points"]
    for i, finger in enumerate(("thumb", "index", "middle", "ring", "little"), 1):
      local = np.r_[pads[finger]["xyz_m"], 1]
      expected = (poses[f"right_{finger}_DIP_link"] @ local)[:3]
      np.testing.assert_allclose(data.site(f"right_finger{i}_tip").xpos, expected, atol=1e-9)

  def test_zero_action_holds_cube_with_gravity_for_five_seconds(self):
    cfg = simulation_defaults()
    spec = get_revo3_spec()
    spec.compiler.inertiafromgeom = mujoco.MjSpec().compiler.inertiafromgeom
    palm = spec.body("right_palm_link")
    palm.pos, palm.quat = ROOT_POS, ROOT_ROT
    x, y, z = cfg["cube_center_palm_m"]
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, np.array(ROOT_ROT), np.array(cfg["cube_rot_palm_wxyz"]))
    cube = spec.worldbody.add_body(name="validation_cube", pos=[-z, y, .5+x], quat=quat)
    cube.add_joint(name="validation_cube_free", type=mujoco.mjtJoint.mjJNT_FREE)
    cube.add_geom(name="validation_cube", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[cfg["cube_edge_m"]/2]*3, mass=.12,
                  friction=[1, .005, .0001], solref=[.015, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    for i in range(21):
      data.qpos[model.jnt_qposadr[i]] = cfg["joint_pos"][model.joint(i).name]
    data.ctrl[:] = data.qpos[:21]
    mujoco.mj_step(model, data, nstep=1000)
    self.assertTrue(np.isfinite(data.qpos).all())
    self.assertGreater(data.body("validation_cube").xpos[2], .52)
    self.assertLess(np.linalg.norm(data.body("validation_cube").xpos[:2]-[-z, y]), .05)
    self.assertGreater(data.ncon, 0)


if __name__ == "__main__":
  unittest.main()
