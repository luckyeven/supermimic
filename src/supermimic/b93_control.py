"""Run-local B93 simulation controls shared by training, evaluation and CPU Play.

PD rule from HybridRobotics/whole_body_tracking, robots/g1.py. The five
MOTOREVO rotors have no published inertia in the B93 catalogue. Use the
zero-pose free-axis inertia 1 / diag(inv(M)) as a tuning proxy, not extra
armature. The mass matrix already includes linkage terms. Do not double
parallel outputs, change the learned action coordinates or deploy to hardware.
"""

import csv
import math
from pathlib import Path

PEAK_PD = "peak-bm10-z2-free-v1"
HIP_MATCH_PD = "peak-bm10-z2-free-hip-match-v2"


def peak_profile(rows, *, match_hip=False):
  """Derive the full signed configuration from the audited B93 joint table."""
  hz, zeta = 10.0, 2.0
  omega = math.tau * hz
  axes = []
  for r in rows:
    J = float(r["I_free_kg_m2"])
    tau = float(r["motor_peak_nm"]) * float(r["effort_factor"])
    if not (0 < J < math.inf and 0 < float(r["effort"]) < tau < math.inf):
      raise ValueError(f"Invalid inertia or torque for {r['name']}")
    axes.append(
      dict(
        name=r["name"], effort=tau, stiffness=J * omega**2, damping=2 * zeta * J * omega
      )
    )
  if len(axes) != 31 or len({a["name"] for a in axes}) != 31:
    raise ValueError("B93 needs 31 distinct control axes")
  profile = dict(
    version=PEAK_PD,
    simulation_only=True,
    frequency_hz=hz,
    damping_ratio=zeta,
    inertia_proxy="I_free_kg_m2",
    torque="motor_peak_nm * effort_factor",
    action_map="unchanged",
    axes=axes,
  )
  if match_hip:
    # Copy gains only. Roll retains its own inertia, axis, force and action map.
    by_name = {a["name"]: a for a in axes}
    profile["version"] = HIP_MATCH_PD
    profile["gain_sources"] = {}
    for side in ("left", "right"):
      dst, src = f"{side}_hip_roll", f"{side}_hip_pitch"
      profile["gain_sources"][dst] = src
      for key in ("stiffness", "damping"):
        by_name[dst][key] = by_name[src][key]
  return profile


def controls_for(rows, profile):
  if profile is None:
    return rows
  if profile != peak_profile(rows, match_hip=profile.get("version") == HIP_MATCH_PD):
    raise ValueError("Unknown or inconsistent B93 control profile")
  return [dict(r, **a) for r, a in zip(rows, profile["axes"], strict=True)]


def read_rows(assets: Path):
  with (assets / "joint_parameters.csv").open(encoding="utf-8-sig", newline="") as f:
    return list(csv.DictReader(f))


def export_controls(directory, rows, profile, previous=None):
  with (directory / "control.csv").open("w", encoding="utf-8-sig", newline="") as f:
    out = csv.writer(f)
    out.writerow(
      [
        "axis",
        "name",
        "motors",
        "model",
        "transmission",
        "motor_peak_Nm",
        "effort_factor",
        "J_free_proxy_kg_m2",
        "old_limit_Nm",
        "peak_limit_Nm",
        "old_Kp",
        "Kp_Nm_per_rad",
        "old_Kd",
        "Kd_Nms_per_rad",
        "gain_source",
      ]
    )
    before = controls_for(rows, previous)
    for i, (r, a) in enumerate(zip(before, controls_for(rows, profile), strict=True)):
      out.writerow(
        [
          i,
          r["name"],
          r["motors"],
          r["model"],
          r["transmission"],
          r["motor_peak_nm"],
          r["effort_factor"],
          r["I_free_kg_m2"],
          r["effort"],
          a["effort"],
          r["stiffness"],
          a["stiffness"],
          r["damping"],
          a["damping"],
          profile.get("gain_sources", {}).get(r["name"], r["name"]),
        ]
      )


def check_compiled(model, profile):
  """Check final position actuator coefficients after MJCF import and mjlab setup."""
  if profile is None:
    return
  if model.nu != 31:
    raise ValueError("Incorrect B93 actuator count")
  for i, axis in enumerate(profile["axes"]):
    j = model.actuator_trnid[i, 0]
    name = model.joint(j).name.split("/")[-1]
    values = (
      *model.actuator_forcerange[i],
      model.actuator_gainprm[i, 0],
      *model.actuator_biasprm[i, :3],
      model.actuator_gear[i, 0],
    )
    limit, kp, kd = axis["effort"], axis["stiffness"], axis["damping"]
    expected = (-limit, limit, kp, 0.0, -kp, -kd, 1.0)
    if (
      name != axis["name"]
      or not model.actuator_forcelimited[i]
      or model.jnt_actfrclimited[j]
      or not all(
        math.isclose(v, e, rel_tol=1e-6) for v, e in zip(values, expected, strict=True)
      )
    ):
      raise ValueError(
        f"Compiled B93 actuator mismatch {i} {name}: {values} vs {expected}"
      )
