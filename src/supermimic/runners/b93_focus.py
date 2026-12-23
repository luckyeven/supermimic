"""B93 phase costs shared by physical rollouts and the differentiable learner.

Compare link origins and foot attitudes to their reference, not to a guessed
ground offset. Positions use local world coordinates (remove env_origins).
No contact force is inferred from a pose. Frame numbers are at 50 Hz.
"""

from __future__ import annotations

import torch

FOCUS = ("rise-front", "rise-right", "rise-left", "show-spin")
LENGTHS = (386, 534, 534, 200)
# Frame counts, onset of the main rotation, final landing contact. These
# boundaries belong to the reviewed 50 Hz tracks, including the shorter flights.
COMBO_FLIGHTS = ((80, 106), (115, 141), (150, 176), (187, 215))
FLIP_TIMING = {
  "F01": (193, 58, 114),
  "F02": (185, 70, 118),
  "F03": (185, 71, 97),
  "F04": (194, 73, 100),
  "F05": (201, 66, 130),
  "F06": (201, 66, 130),
  "F07": (294, COMBO_FLIGHTS[0][0], COMBO_FLIGHTS[-1][1]),
}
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
  """Compute phase-specific and whole-clip costs for all loaded motions."""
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
    elif key in FLIP_TIMING:
      # All targets follow the rotating reference, including inverted poses.
      # Avoid a fixed floor or upright target in free flight and hand support.
      aerial = key in {"F03", "F04", "F07"}
      w[:, 0] = 0.18
      w[:, 3] = 0.16 if aerial else 0.08
      w[:, 5:7] = 0.075
      w[:, 17:19] = 0.035 if aerial else 0.105
      w[:, 19] = 0.14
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
  scales = SCALES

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
      self.scale = torch.tensor(self.scales, device=device)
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
    return self.from_bodies(*self._simulation(env))

  @staticmethod
  def _simulation(env):
    from mjlab.utils.lab_api.math import matrix_from_quat

    cmd = env.command_manager.get_term("motion")
    return (
      cmd.time_steps,
      (
        cmd.robot_body_pos_w - env.scene.env_origins[:, None, :],
        matrix_from_quat(cmd.robot_body_quat_w),
        cmd.robot_body_lin_vel_w,
        cmd.robot_body_ang_vel_w,
      ),
    )


class RecoveryCost(B93BalancedCost):
  """Emphasize the approach to lift-off and the two-foot tuck, in both learners."""

  @staticmethod
  def weight_table(names, ends):
    table = balanced_weights(names, ends)
    for name in FOCUS[:3]:
      end = int(ends[names.index(name)])
      w = table[end - LENGTHS[0] : end]
      # Window offsets are in the common prone sequence, not in the side roll.
      w[48:145, 1:3] += 0.09  # pelvis horizontal velocity
      w[84:154, 3] += 0.12  # lift, then absorb landing
      w[48:154, 17:19] += 0.075  # wrist height through hand support
      w[103:154, 5:7] += 0.08  # track actual toe clearance, including flight
      w[103:173, 7:11] += 0.08  # gather feet under pelvis
      w[145:201, 15:17] += 0.06  # sole attitude only after touchdown
    return table


class FlipCost(RecoveryCost):
  """Track signed rotation through inversion, then the reference landing.

  Only the reward gets extra channels. Actor inputs and the 64 older motion
  costs stay unchanged, including the independent rise and spin curricula.
  """

  # World angular velocity x/y and the world vertical in pelvis coordinates.
  scales = (*SCALES, 4.0, 4.0, 0.5, 0.5, 0.5)

  def __init__(self, cfg, env):
    from mjlab.utils.lab_api.math import matrix_from_quat

    from supermimic.runners.b93_airturn import AirTurn

    super().__init__(cfg, env)
    m = env.command_manager.get_term("motion").motion
    end = int(m.motion_ends[m.motion_names.index("F07")])
    start = end - FLIP_TIMING["F07"][0]
    with torch.inference_mode(False), torch.no_grad():
      pos, quat, v, omega = m.body_state(torch.arange(start, end, device=self.feet.device))
      self.turn = AirTurn(
        start, self.feet, env.sim.mj_model, env.command_manager.get_term("motion").cfg.body_names,
        (pos, matrix_from_quat(quat), v, omega),
      )
    self.physical_turn = None

  def from_transition(self, times, bodies, prev):
    extra, state = self.turn.evaluate(times, bodies, prev)
    return self.from_bodies(times, bodies) + extra, state

  def __call__(self, env):
    value, self.physical_turn = self.from_transition(*self._simulation(env), self.physical_turn)
    return value

  def finish_turn(self, ids):
    if self.physical_turn is None:
      return torch.zeros_like(ids, dtype=torch.bool)
    passed = self.physical_turn.passed()[ids]
    # Even if a reset randomly picks the next frame, never inherit a flight.
    self.physical_turn.frame[ids] = -1000
    return passed

  def features(self, pos, rot, v, omega):
    base = super().features(pos, rot, v, omega)
    return torch.cat((base, omega[:, 0, :2], rot[:, 0, 2, :]), dim=1)

  @staticmethod
  def weight_table(names, ends):
    table = torch.nn.functional.pad(RecoveryCost.weight_table(names, ends), (0, 5))
    for key, (length, onset, land) in FLIP_TIMING.items():
      i = names.index(key)
      start = int(ends[i - 1]) if i else 0
      w = table[start:int(ends[i])]
      if len(w) != length:
        raise ValueError(f"{key} timing changed; update flip phases first")
      if key == "F07":
        # Keep the traveling speed through each punch. All targets (including
        # foot velocities) are reference-relative, never a stationary pose.
        w[:land, 1:3] = 0.13
        w[54:land, 0] += 0.07
        w[54:land, 3] += 0.10
        w[54:land + 32, 22:25] = 0.12
        w[55:176, 21] = 0.28  # forward rotation, including the two rebounds
        w[176:land + 5, 4] = 0.18
        w[176:land + 5, 20:22] = 0.10
        for contact, release in ((69, 80), (106, 115), (141, 150), (176, 187),
                                 (land, land + 32)):
          w[contact - 9:release, 7:11] = 0.075
          w[contact:release, 5:7] += 0.055
          w[contact:release, 11:15] = 0.045
          w[contact:release, 15:17] = 0.07
        w[land:, 1:4] = 0.10
        # Let the controller distribute the braking and push over stance
        # instead of matching the abrupt compression of the reference.
        w[176:188, 1:4] *= .45
        w[176:188, 7:11] *= .5
        continue
      side = key in ("F05", "F06")
      aerial = key in ("F03", "F04")
      moving = w[onset - 22:land + 12]
      moving[:, 20 if side else 21] = 0.27 if aerial else 0.17
      moving[:, 22:25] = 0.12
      moving[:, 0] += 0.07
      moving[:, 3] += 0.11 if aerial else 0.05
      if side:
        # Track hand height and lateral travel during alternate hand support.
        moving[:, 17:19] += 0.07
        moving[:, 2] = 0.12
      # Relative foot placement before impact; damp slip only after contact.
      w[land - 10:land + 24, 7:11] = 0.065
      settling = w[land:land + 32]
      settling[:, 5:7] += 0.055
      settling[:, 11:15] = 0.045
      settling[:, 15:17] = 0.07
      settling[:, 22:25] = 0.12
    return table
