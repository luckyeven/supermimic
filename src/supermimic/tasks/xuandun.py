"""B93 output-coordinate tracking for simulation, with bundled model assets.

Keep the authored hinge axes, masses, inertias and 41 contact boxes.  The B93
actuator effort limits are already expressed at the equivalent output axes;
there is no second gear ratio or extra motor for a parallel linkage.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg

from supermimic.b93_control import controls_for, read_rows

from .env_cfgs import gencoord_env_cfg

TASK_ID = "SuperMimic-GenCoord-XuanDun"
ASSETS = Path(__file__).resolve().parents[3] / "assets" / "xuandun_b93_v4"
MJCF = ASSETS / "xuandun_b93.xml"
SOLIDS = ("L_FOOT_c0", "L_FOOT_c1", "R_FOOT_c0", "R_FOOT_c1")


def _parameters(assets=ASSETS):
  settings = json.loads((assets / "config/training.json").read_text(encoding="utf8"))
  rows = read_rows(assets)
  names = [r["name"] for r in rows]
  if names != settings["order"] or len(set(names)) != 31 or len(rows) != 31:
    raise ValueError("B93 joint manifest mismatch")
  return settings, rows


def _spec(visual: bool, assets=ASSETS) -> mujoco.MjSpec:
  settings, rows = _parameters(assets)
  xml = ET.parse(assets / "xuandun_b93.xml").getroot()
  world = xml.find("worldbody")
  motors = xml.find("actuator")
  sensors = xml.find("sensor")
  compiler = xml.find("compiler")
  assert world is not None and motors is not None and sensors is not None
  assert compiler is not None
  root = world.find("body")
  assert root is not None and root.get("name") == settings["pelvis"]
  if [b.get("name") for b in root.iter("body")] != [
    settings["pelvis"],
    *(r["link"] for r in rows),
  ]:
    raise ValueError("B93 body ordering disagrees with joint_parameters.csv")
  for j, motor, row in zip(root.iter("joint"), motors, rows, strict=True):
    name = row["name"]
    effort = float(row["effort"])
    limits = tuple(map(float, j.attrib["range"].split()))
    if not (
      j.get("name") == motor.get("joint") == motor.get("name") == name
      and motor.tag == "motor"
      and float(motor.attrib["gear"]) == 1
      and all(
        math.isclose(a, b)
        for a, b in zip(
          map(float, motor.attrib["ctrlrange"].split()), (-effort, effort), strict=True
        )
      )
      and math.isclose(limits[0], float(row["lower"]))
      and math.isclose(limits[1], float(row["upper"]))
      and math.isclose(float(j.attrib["armature"]), float(row["armature_sim_kg_m2"]))
    ):
      raise ValueError(f"B93 actuator or hinge mismatch: {name}")

  # mjlab owns the terrain, simulator options and actuator definitions.
  for tag in ("option", "visual", "actuator"):
    el = xml.find(tag)
    if el is not None:
      xml.remove(el)
  for el in list(world):
    if el.tag == "light" or el.get("name") == "floor":
      world.remove(el)
  if visual:
    compiler.set("meshdir", assets.as_posix() + "/")
  else:
    # Visual records have zero density and no contacts. Skip GPU mesh allocation
    # in the training scene; play uses the original meshes with the same physics.
    asset = xml.find("asset")
    assert asset is not None
    xml.remove(asset)
    for b in root.iter("body"):
      for g in b.findall("geom[@type='mesh']"):
        if not all(g.get(k) == "0" for k in ("contype", "conaffinity", "density")):
          raise ValueError("Cannot strip a physical mesh")
        b.remove(g)
  # Give the randomised sole materials priority over the flat terrain.
  for name in SOLIDS:
    pad = root.find(f".//geom[@name='{name}']")
    assert pad is not None
    pad.set("priority", "1")

  # The physical IMUs have -90 degree yaw. SuperMimic synthesises pelvis-frame
  # rates. Keep both real sites and sample a virtual aligned IMU at the root.
  ET.SubElement(root, "site", name="tracking_origin", size=".001", rgba="0 0 0 0")
  ET.SubElement(sensors, "gyro", name="imu_ang_vel", site="tracking_origin")
  ET.SubElement(sensors, "velocimeter", name="imu_lin_vel", site="tracking_origin")
  return mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))


def train_spec() -> mujoco.MjSpec:
  return _spec(False)


def play_spec() -> mujoco.MjSpec:
  return _spec(True)


def xuandun_env_cfg(
  play: bool = False, *, assets=ASSETS, control=None
) -> ManagerBasedRlEnvCfg:
  settings, rows = _parameters(assets)
  cfg = gencoord_env_cfg(play=play)
  # Keep the source XML and armatures unchanged. Only the position actuators
  # use the optional run-specific torque limits and gains.
  rows = controls_for(rows, control)
  actuators = tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(r["name"],),
      stiffness=float(r["stiffness"]),
      damping=float(r["damping"]),
      effort_limit=float(r["effort"]),
    )
    for r in rows
  )
  cfg.scene.entities = {
    "robot": EntityCfg(
      spec_fn=partial(_spec, play, assets),
      init_state=EntityCfg.InitialStateCfg(
        pos=tuple(settings["start_world_xyz_m"]),
        rot=tuple(settings["base_quat_wxyz"]),
        joint_pos={r["name"]: float(r["home_rad"]) for r in rows},
      ),
      articulation=EntityArticulationInfoCfg(
        actuators=actuators, soft_joint_pos_limit_factor=1.0
      ),
    )
  }
  # The base env drops the self-collision reward. Keep actual collision pairs
  # enabled, but remove the old robot-specific history-only contact sensor.
  cfg.scene.sensors = ()
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  # Unbounded policy output with a per-axis affine scale. The CSV residual
  # scale is not a full-pose mapping. Two policy units span the larger side.
  action.scale = {
    r["name"]: 0.5
    * max(float(r["action_negative_rad"]), float(r["action_positive_rad"]))
    for r in rows
  }
  if "policy_radians_per_unit" in settings:
    # Keep the trained policy map when extending mechanical limits.
    scale = settings["policy_radians_per_unit"]
    if list(scale) != settings["order"] or any(
      not 0 < v < math.inf for v in scale.values()
    ):
      raise ValueError("Invalid B93 policy map")
    action.scale = scale
  cmd = cfg.commands["motion"]
  assert isinstance(cmd, MotionCommandCfg)
  cmd.anchor_body_name = settings["pelvis"]
  cmd.body_names = (settings["pelvis"], *(r["link"] for r in rows))
  # Reset at the collision-corrected reference. The generic upright pose
  # jitter can push the head or wrists through the floor on a prone start.
  # Keep friction, root COM and encoder variations independent of the pose.
  cmd.pose_range = {}
  cmd.velocity_range = {}
  cmd.joint_position_range = (0.0, 0.0)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = SOLIDS
  cfg.events["base_com"].params["asset_cfg"].body_names = (settings["pelvis"],)
  cfg.viewer.body_name = settings["pelvis"]
  cfg.sim.mujoco.timestep = settings["dt"]
  cfg.sim.mujoco.integrator = "implicitfast"
  # Keep the B93 timestep and tolerances. Allow extra Newton iterations
  # when the get-up references put several body segments in contact.
  cfg.sim.mujoco.iterations = max(settings["solver_pos_iters"], 32)
  # The upright default (20) exhausted the line search during floor contacts.
  cfg.sim.mujoco.ls_iterations = 100
  cfg.decimation = settings["decimation"]
  # Four sole boxes alone may produce 16 contacts. Get-ups also touch body,
  # wrists and shanks. Termination compares against the reference height/tilt.
  cfg.sim.nconmax = 96
  cfg.sim.njmax = 448
  return cfg
