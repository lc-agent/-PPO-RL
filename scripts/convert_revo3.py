"""Reproduce the Revo3 MJCF from the supplied URDF and its original meshes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

DATA = Path(__file__).resolve().parents[1] / "src/wuji_mjlab/assets/robots/revo3/data"
FINGERS = ("thumb", "index", "middle", "ring", "little")


def numbers(value):
  return [float(x) for x in value.split()]


def fmt(values):
  return " ".join(format(x, ".17g") for x in values)


def quaternion(rpy):
  r, p, y = [x / 2 for x in rpy]
  cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
  return (cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
          cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy)


def transform(node):
  if node is None:
    return {}
  return {"pos": node.get("xyz", "0 0 0"),
          "quat": fmt(quaternion(numbers(node.get("rpy", "0 0 0"))))}


def body_name(name):
  if name == "right_hand_base_link":
    return "right_palm_link"
  if name == "right_palm_link":
    return "right_palm_shell_link"
  for i, finger in enumerate(FINGERS, 1):
    parts = {"CMP": 0, "CMR": 1, "MCP": 2, "PIP": 3, "DIP": 4} if i == 1 else {"MPR": 1, "MCP": 2, "PIP": 3, "DIP": 4}
    for part, index in parts.items():
      if name == f"right_{finger}_{part}_link":
        return f"right_finger{i}_link{index}"
  return name


def collision_name(link, index):
  if link == "right_hand_base_link":
    return "right_palm_collision"
  for i, finger in enumerate(FINGERS, 1):
    if link == f"right_{finger}_DIP_rubber_link":
      return f"right_finger{i}_tip_sensor_col"
    if link.startswith(f"right_{finger}_"):
      mapped = body_name(link)
      if mapped == link:
        mapped = f"right_finger{i}_" + link.removeprefix(f"right_{finger}_")
      return mapped + ("_col" if index == 0 else f"_piece{index}_col")
  return link + ("_col" if index == 0 else f"_piece{index}_col")


def convert_screen_mesh(path):
  ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
  mesh = ET.parse(path).getroot().find(".//c:mesh", ns)
  sources = {}
  for source in mesh.findall("c:source", ns):
    values = numbers(source.find("c:float_array", ns).text)
    stride = int(source.find("c:technique_common/c:accessor", ns).get("stride"))
    sources[source.get("id")] = [values[i:i+stride] for i in range(0, len(values), stride)]
  position = mesh.find("c:vertices/c:input", ns).get("source").lstrip("#")
  triangles = mesh.find("c:triangles", ns)
  inputs = {item.get("semantic"): (int(item.get("offset")), item.get("source").lstrip("#"))
            for item in triangles.findall("c:input", ns)}
  output = DATA / "generated_meshes" / (path.stem + ".obj")
  output.parent.mkdir(exist_ok=True)
  lines = ["# Revo3 screen geometry converted from the supplied DAE"]
  for row in sources[position]:
    lines.append("v " + fmt(row))
  for semantic, prefix in (("TEXCOORD", "vt"), ("NORMAL", "vn")):
    if semantic in inputs:
      lines.extend(prefix + " " + fmt(row) for row in sources[inputs[semantic][1]])
  values = [int(x) for x in triangles.find("c:p", ns).text.split()]
  stride = max(offset for offset, _ in inputs.values()) + 1
  vertices = []
  for i in range(0, len(values), stride):
    vertex = values[i + inputs["VERTEX"][0]] + 1
    uv = str(values[i + inputs["TEXCOORD"][0]] + 1) if "TEXCOORD" in inputs else ""
    normal = str(values[i + inputs["NORMAL"][0]] + 1) if "NORMAL" in inputs else ""
    vertices.append(f"{vertex}/{uv}/{normal}")
  lines.extend("f " + " ".join(vertices[i:i+3]) for i in range(0, len(vertices), 3))
  output.write_text("\n".join(lines) + "\n")
  return output


def convert():
  urdf = DATA / "description/urdf/revo3_right.urdf"
  source = ET.parse(urdf).getroot()
  model = ET.Element("mujoco", model="revo3-right-21dof")
  ET.SubElement(model, "compiler", angle="radian", autolimits="true", fusestatic="true", inertiafromgeom="false")
  ET.SubElement(model, "option", timestep="0.005", integrator="implicitfast", cone="elliptic")
  defaults = ET.SubElement(model, "default")
  ET.SubElement(defaults, "joint", damping="0", armature="0.00002", frictionloss="0.002")
  visual = ET.SubElement(defaults, "default", {"class": "revo3_visual"})
  ET.SubElement(visual, "geom", contype="0", conaffinity="0", group="2", density="0")
  collision = ET.SubElement(defaults, "default", {"class": "revo3_collision"})
  ET.SubElement(collision, "geom", group="3", friction="1.0 0.005 0.0001", solref="0.015 1", solimp="0.9 0.95 0.001")
  assets = ET.SubElement(model, "asset")
  ET.SubElement(assets, "texture", name="revo3_screen", type="2d",
                file="../description/meshes/hands/visual/textures/revo3_screen.png")
  ET.SubElement(assets, "material", name="revo3_screen", texture="revo3_screen", emission="0.2")
  world = ET.SubElement(model, "worldbody")
  materials = {m.get("name"): m.find("color").get("rgba") for m in source.findall("material") if m.find("color") is not None}
  links = {link.get("name"): link for link in source.findall("link")}
  children = {}
  for joint in source.findall("joint"):
    children.setdefault(joint.find("parent").get("link"), []).append(joint)
  mesh_files = {}
  joint_order = []

  def add_link(parent, name, joint=None):
    link = links[name]
    attrs = {"name": body_name(name)}
    if joint is not None:
      attrs.update(transform(joint.find("origin")))
    body = ET.SubElement(parent, "body", attrs)
    inertial = link.find("inertial")
    if inertial is not None and float(inertial.find("mass").get("value")) > 0:
      inertia = inertial.find("inertia")
      values = [float(inertia.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
      rpy = numbers(inertial.find("origin").get("rpy", "0 0 0")) if inertial.find("origin") is not None else [0, 0, 0]
      if any(rpy):
        raise ValueError("A nonzero inertial RPY needs tensor rotation before conversion")
      ET.SubElement(body, "inertial", mass=inertial.find("mass").get("value"),
                    pos=inertial.find("origin").get("xyz", "0 0 0") if inertial.find("origin") is not None else "0 0 0",
                    fullinertia=fmt(values))
    if joint is not None and joint.get("type") != "fixed":
      if joint.get("type") != "revolute":
        raise ValueError(f"Unsupported joint: {joint.attrib}")
      limit = joint.find("limit")
      ET.SubElement(body, "joint", name=joint.get("name"), type="hinge",
                    axis=joint.find("axis").get("xyz"), range=f"{limit.get('lower')} {limit.get('upper')}")
      joint_order.append(joint.get("name"))
    for kind in ("visual", "collision"):
      for index, item in enumerate(link.findall(kind)):
        geometry = item.find("geometry")[0]
        attrs = transform(item.find("origin"))
        attrs["class"] = f"revo3_{kind}"
        attrs["name"] = f"{body_name(name)}_visual_{index}" if kind == "visual" else collision_name(name, index)
        if geometry.tag == "mesh":
          path = (urdf.parent / geometry.get("filename")).resolve()
          if path.suffix.lower() == ".dae":
            path = convert_screen_mesh(path)
            attrs["material"] = "revo3_screen"
          relative = path.relative_to(DATA.resolve()).as_posix()
          key = re.sub(r"[^A-Za-z0-9_]", "_", relative)
          if key not in mesh_files:
            ET.SubElement(assets, "mesh", name=key, file="../" + relative,
                          **({"scale": geometry.get("scale")} if geometry.get("scale") else {}))
            mesh_files[key] = relative
          attrs.update(type="mesh", mesh=key)
        elif geometry.tag == "box":
          attrs.update(type="box", size=fmt([x/2 for x in numbers(geometry.get("size"))]))
        elif geometry.tag == "sphere":
          attrs.update(type="sphere", size=geometry.get("radius"))
        elif geometry.tag == "cylinder":
          attrs.update(type="cylinder", size=f"{geometry.get('radius')} {float(geometry.get('length'))/2}")
        else:
          raise ValueError(f"Unsupported geometry: {geometry.tag}")
        if kind == "visual":
          material = item.find("material")
          if material is not None:
            color = material.find("color")
            attrs["rgba"] = color.get("rgba") if color is not None else materials.get(material.get("name"), "0.8 0.8 0.8 1")
        ET.SubElement(body, "geom", attrs)
    for child in children.get(name, []):
      add_link(body, child.find("child").get("link"), child)

  add_link(world, "right_hand_base_link")
  assert len(joint_order) == len(set(joint_order)) == 21
  target = DATA / "mjcf/revo3_right.xml"
  target.parent.mkdir(exist_ok=True)
  ET.indent(model, space="  ")
  ET.ElementTree(model).write(target, encoding="utf-8", xml_declaration=True)
  positions = {name: float(value) for name, value in re.findall(
    r"^\s+(right_\w+_joint):\s*([\d.+-]+)", (DATA / "calibration/initial_positions_right.yaml").read_text(), re.M)}
  assert set(positions) == set(joint_order)
  config = DATA / "simulation_defaults.json"
  if not config.exists():
    config.write_text(json.dumps({"calibration_status": "simulation baseline; not hardware-identified",
      "kp_Nm_per_rad": 2.0, "kd_Nm_s_per_rad": 0.08, "effort_limit_Nm": 0.5,
      "joint_pos": positions, "cube_center_palm_m": [0.05, 0.0, 0.135], "cube_edge_m": 0.054}, indent=2) + "\n")
  manifest = {"urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
    "mjcf_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "joint_order": joint_order,
    "body_aliases": {name: body_name(name) for name in links if name != body_name(name)},
    "mesh_sha256": {file: hashlib.sha256((DATA/file).read_bytes()).hexdigest() for file in mesh_files.values()}}
  (DATA / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(f"Converted {len(joint_order)} joints and {len(mesh_files)} meshes: {target}")


if __name__ == "__main__":
  convert()
