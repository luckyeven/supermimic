"""B93 phase costs shared by physical rollouts and the differentiable learner.

Compare link origins and foot attitudes to their reference, not to a guessed
ground offset. Positions use local world coordinates (remove env_origins).
No contact force is inferred from a pose. Frame numbers are at 50 Hz.
"""

from __future__ import annotations

import torch

FOCUS = ("rise-front", "rise-right", "rise-left", "show-spin")
LENGTHS = (386, 534, 534, 200)
# Per-axis tracking scales in m, m/s, rad/s or dimensionless matrix entries.
# z, velocity xyz, yaw rate, feet z, feet xy relative to pelvis, feet xy
# velocity, foot tilt, wrist z, and chest height relative to the pelvis.
SCALES = (
  0.13,
  1.8,
  1.8,
  0.9,
  4.0,
  0.09,
  0.09,
  0.18,
  0.18,
  0.18,
  0.18,
  0.8,
  0.8,
  0.8,
  0.8,
  0.35,
  0.35,
  0.10,
  0.10,
  0.12,
)


def balanced_weights(names, ends):
  """Compute the phase-specific and whole-clip costs for all 64 motions."""
  stops = [int(e) for e in ends]
  starts = [0, *stops[:-1]]
  table = torch.zeros((stops[-1], len(SCALES)))
  for key, length in zip(FOCUS, LENGTHS, strict=True):
    i = names.index(key)
    if stops[i] - starts[i] != length:
      raise ValueError(f"{key}: expected the 50 Hz reference")
    w = table[starts[i] : stops[i]]
    if key.startswith("rise"):
      # The roll-to-prone lead-in is unique; do not anchor hands or feet there.
      w = w[length - 386 :]
      w[51:, 0] = 0.30
      w[85:310, 3] = 0.18
      w[92:310, 5:7] = 0.16
      w[110:310, 7:11] = 0.075
      w[145:, 11:15] = 0.055  # planted phase only, track reference slip
      w[145:, 15:17] = 0.085
      w[51:270, 17:19] = 0.105  # support, then release
      w[178:, 19] = 0.16
      w[310:, 1:4] = 0.09
    else:
      # Short running flights precede left-foot push-off at frames 71..81.
      # The main flight is 82..117. Do not reward planting a foot in flight.
      w[:, 0] = 0.27
      w[:82, 1:3] = 0.23
      w[:82, 3] = 0.16
      w[:82, 5:7] = 0.13
      w[:82, 7:11] = 0.06
      w[71:82, 3] = 0.27
      w[68:116, 4] = 0.12
      w[82:118, 3] = 0.08
      w[82:118, 5:7] = 0.09
      w[95:114, 7:9] = 0.11  # left foot extension relative to pelvis
      w[118:, 3] = 0.18
      w[118:, 5:7] = 0.13
      w[118:, 7:11] = 0.06
      w[118:, 19] = 0.13
      w[150:, 11:15] = 0.055
      w[150:, 15:17] = 0.08

  start = 0
  for key, stop in zip(names, ends, strict=True):
    w = table[start:stop]
    start = stop
    if key in {"walk", "run"} or (key.startswith("L") and key[1:].isdigit()):
      # Root velocity, foot height, pelvis-relative XY, foot velocity. None
      # enforces a planted foot during swing, flight, or direction changes.
      w[:, 1:3] = 0.10
      w[:, 5:7] = 0.08
      w[:, 7:11] = 0.085
      w[:, 11:15] = 0.025
    elif key == "kick-switch":
      w[:, 5:7] = 0.10
      w[:, 7:11] = 0.065
    elif key.startswith("boxing-") or key in {
      "show-body",
      "show-shoulder",
      "show-charge",
    }:
      w[:, 17:19] = 0.065
  return table


class B93BalancedCost:
  """A bounded cost; its negative weight keeps the old reward ceiling valid."""

  weight_table = staticmethod(balanced_weights)

  def __init__(self, cfg, env):
    from mjlab.utils.lab_api.math import matrix_from_quat

    cmd = env.command_manager.get_term("motion")
    m = cmd.motion
    if abs(m.fps - 50) > 1e-6 or cmd.motion_anchor_body_index != 0:
      raise ValueError("Expected B93 with root first and 50 Hz")
    device = m.motion_ends.device
    names = list(cmd.cfg.body_names)
    # Build device indices once. List-based indexing copies a CPU tensor
    # inside every rollout and is not compatible with CUDA graph replay.
    with torch.inference_mode(False):
      self.feet = torch.tensor([names.index(k + "_FOOT") for k in "LR"], device=device)
      self.wrists = torch.tensor(
        [names.index(k + "_WRIST_Y_S") for k in "LR"], device=device
      )
    self.chest = names.index("WAIST_P_S")
    self.weight = self.weight_table(m.motion_names, m.motion_ends.tolist()).to(device)
    with torch.inference_mode(False), torch.no_grad():
      self.scale = torch.tensor(SCALES, device=device)
      pos, quat, v, omega = m.body_state(torch.arange(m.time_step_total, device=device))
      self.target = self.features(pos, matrix_from_quat(quat), v, omega)

  def features(self, pos, rot, v, omega):
    feet = pos[:, self.feet]
    return torch.cat(
      (
        pos[:, 0, 2:3],
        v[:, 0],
        omega[:, 0, 2:3],
        feet[:, :, 2],
        (feet[:, :, :2] - pos[:, 0:1, :2]).flatten(1),
        v[:, self.feet, :2].flatten(1),
        rot[:, self.feet, 2, 0],
        pos[:, self.wrists, 2],
        pos[:, self.chest, 2:3] - pos[:, 0, 2:3],
      ),
      dim=1,
    )

  def from_bodies(self, times, bodies):
    error = (self.features(*bodies) - self.target[times]) / self.scale
    # Smooth, zero at the target. No discontinuity at a manual success threshold.
    return ((1 - torch.rsqrt(1 + error.square())) * self.weight[times]).sum(-1)

  def __call__(self, env):
    from mjlab.utils.lab_api.math import matrix_from_quat

    cmd = env.command_manager.get_term("motion")
    return self.from_bodies(
      cmd.time_steps,
      (
        cmd.robot_body_pos_w - env.scene.env_origins[:, None, :],
        matrix_from_quat(cmd.robot_body_quat_w),
        cmd.robot_body_lin_vel_w,
        cmd.robot_body_ang_vel_w,
      ),
    )
