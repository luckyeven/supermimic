"""Physical F07 scoring shared by the live viewer and CPU checkpoint review.

The timestamps are the B93 reference's 50 Hz frame coordinates. Sampling in
Play is at the 400 Hz physics rate. Thresholds define a simulation acceptance
test, not a mechanical limit or a hardware safety margin.
"""

import math

import numpy as np

FPS = 50
FRAME, LEFT, RIGHT, OTHER, YAW, PITCH, UP, X, Y, Z = range(10)
FRONT = ((69, 106), (106, 141), (141, 176))
PUNCH, TOUCH = 187, 215
FULL_TURN = 360.0
MAX_TURN = 380.0
HEIGHT_EPS = 1e-6  # metres, floor roundoff also present in the reference NPZ


def _crossing(z0, z1):
  """Time fraction to first zero clearance, bounded by adjacent substeps."""
  return float(np.clip(z0 / (z0 - z1), 0.0, 1.0))


def _flight(a, z, first, end):
  # first is the first airborne sample; end is the first grounded sample or
  # len(a) during live playback. Exclude all grounded yaw from the integral.
  landed = end < len(a)
  span = a[first - 1 : end + 1]
  yaw = np.rad2deg(np.unwrap(span[:, YAW]))
  t = span[:, FRAME].copy()
  u = _crossing(z[first - 1], z[first])
  for row in (yaw, t):
    row[0] += u * (row[1] - row[0])
    if landed:
      v = _crossing(z[end - 1], z[end])
      row[-1] = row[-2] + v * (row[-1] - row[-2])
  return yaw, t, landed


def _front_flips(a, ground):
  pitch = np.rad2deg(np.unwrap(a[:, PITCH]))
  turns = []
  valid = True
  for start, end in FRONT:
    i, j = np.searchsorted(a[:, FRAME], [start, end])
    delta = float(pitch[j] - pitch[i])
    turns.append(delta)
    # Each front flip needs a real airborne inversion followed by support.
    landed = (a[:, FRAME] >= end - 6) & (a[:, FRAME] < end + 7)
    upside_down = (a[i:j, UP] < -0.6) & ~ground[i:j]
    valid &= bool(290 <= delta <= 430 and upside_down.any() and ground[landed].any())
  return valid, turns


def score_samples(a, finished):
  """Use only the first sustained departure after flip three, never sum hops."""
  result = dict(
    passed=False, twist_pass=False, landing_pass=False, phase="before",
    air_yaw_deg=0.0, reasons=[],
  )
  if not len(a):
    return result
  reasons = result["reasons"]
  z = np.minimum(a[:, LEFT], a[:, RIGHT])
  z[np.abs(z) <= HEIGHT_EPS] = 0
  z[a[:, OTHER] > 0] = np.minimum(z[a[:, OTHER] > 0], 0)
  ground = z <= 0
  now = a[-1, FRAME]
  if now < PUNCH - 8:
    return result
  # Reject toe chatter below 5 mm or 40 ms. Once a departure is identified,
  # even one substep of renewed contact ends it irrevocably.
  starts = np.flatnonzero(ground[:-1] & ~ground[1:]) + 1
  ends = np.flatnonzero(~ground[:-1] & ground[1:]) + 1
  chosen = None
  for i in starts:
    if not PUNCH - 8 <= a[i, FRAME] <= PUNCH + 10:
      continue
    p = np.searchsorted(ends, i)
    j = int(ends[p]) if p < len(ends) else len(a)
    if j == len(a) or (a[j, FRAME] - a[i, FRAME] >= 2 and z[i:j].max() >= .005):
      chosen = (i, j)
      break
  if chosen is None:
    if now <= PUNCH + 10:
      return result
    result["phase"] = "landed"
    reasons.append("missing_flight")
  else:
    i, j = chosen
    yaw, t, landed = _flight(a, z, i, j)
    turn = float(yaw[-1] - yaw[0])
    if abs(turn - FULL_TURN) < 1e-8:
      turn = FULL_TURN  # floating point roundoff, not an angular tolerance
    result.update(
      phase="landed" if landed else "air",
      takeoff_frame=float(t[0]), contact_frame=float(t[-1]) if landed else None,
      duration_s=float((t[-1] - t[0]) / FPS),
      peak_clearance_m=float(z[i:j].max()), air_yaw_deg=turn,
      reverse_deg=float(-np.minimum(np.diff(yaw), 0).sum()),
      launch_heading_deg=float(yaw[0]),
      landing_heading_deg=float((yaw[-1] + 180) % 360 - 180) if landed else None,
    )
    if not landed and not finished:
      return result
    if (not landed or not .30 <= result["duration_s"] <= .78
        or result["peak_clearance_m"] < .04 or abs(t[-1] - TOUCH) > 10):
      reasons.append("missing_flight")
    good, turns = _front_flips(a, ground)
    result["front_pitch_deg"] = turns
    if not good:
      reasons.append("wrong_sequence")
    # Heading is only well defined upright. Bound tilt before accepting yaw,
    # and reject a wind-up on the ground from the third landing.
    if a[i - 1:j + 1, UP].min() < .60:
      reasons.append("inverted")
    prior = np.flatnonzero(ground[:i] & (a[:i, FRAME] >= 171))
    if len(prior):
      pre = np.rad2deg(np.unwrap(a[prior[0]:i, YAW]))
      result["ground_yaw_range_deg"] = float(np.ptp(pre))
      if np.ptp(pre) > 25 or abs(yaw[0]) > 20:
        reasons.append("pre_rotation")
    if result["reverse_deg"] > 6 or yaw.min() < yaw[0] - 3:
      reasons.append("reversal")
    if turn < FULL_TURN:
      reasons.append("short_turn")
    if yaw.max() - yaw[0] > MAX_TURN:
      reasons.append("overspin")
    if landed and abs(result["landing_heading_deg"]) > 22:
      reasons.append("landing_heading")
    if np.any(a[:, OTHER]):
      reasons.append("nonfoot_contact")
    result["twist_pass"] = not reasons
  if finished:
    result["phase"] = "finished"
    # The final pose alone cannot rule out a second jump or another full
    # revolution on the ground while the policy recovers.
    controlled = False
    if chosen is not None and j < len(a):
      post = np.rad2deg(np.unwrap(a[j:, YAW]))
      result["post_yaw_range_deg"] = float(np.ptp(post))
      result["post_rebound_m"] = float(max(0., z[j:].max()))
      controlled = result["post_yaw_range_deg"] <= 25 and result["post_rebound_m"] < .04
    tail = a[a[:, FRAME] >= now - 12]
    result["finish_drift_m"] = float(np.linalg.norm(np.ptp(tail[:, X:Z + 1], axis=0)))
    result["double_support_fraction"] = float(np.mean(
      (tail[:, LEFT] <= HEIGHT_EPS) & (tail[:, RIGHT] <= HEIGHT_EPS)
    ))
    stable = bool(
      result["double_support_fraction"] >= .9 and result["finish_drift_m"] <= .08
      and tail[:, Z].min() >= .94 and tail[:, UP].min() >= .94
      and np.abs(tail[:, YAW]).max() <= math.radians(25)
      and not np.any(a[:, OTHER])
    )
    result["settled_pass"] = stable
    result["post_control_pass"] = controlled
    if not stable or (result["twist_pass"] and not controlled):
      reasons.append("unstable_finish")
    result["landing_pass"] = stable and controlled
    result["passed"] = result["landing_pass"] and result["twist_pass"]
  return result


class TurnJudge:
  """Create immediately after sim.reset('F07'). Never change simulator state."""

  def __init__(self, sim):
    self.sim = sim
    self.dt = sim.m.opt.timestep
    self.last = len(sim.seq["ref"]) - 1
    self.floor = sim.m.geom("floor").id
    self.base = sim.m.body("BASE_S").id
    self.feet = np.array([
      sim.m.geom(f"{side}_FOOT_c{k}").id for side in "LR" for k in range(4)
    ])
    self.foot_set = set(self.feet)
    self.size = sim.m.geom_size[self.feet]
    self.samples = np.empty((self.last * sim.steps, 10))
    self.n = 0

  def observe(self, d):
    # Values all come from the same forward pass. Foot contact includes heel,
    # forefoot, upper foot and ankle boxes; hand/body support also ends flight.
    z = d.geom_xpos[self.feet, 2] - (
      np.abs(d.geom_xmat[self.feet, 6:9]) * self.size
    ).sum(axis=1)
    left, right = z[:4].min(), z[4:].min()
    other = False
    for pair in d.contact.geom:
      if pair[0] == self.floor:
        g = pair[1]
      elif pair[1] == self.floor:
        g = pair[0]
      else:
        continue
      if g not in self.foot_set:
        other = True
      elif g in self.feet[:4]:
        left = min(0, left)
      else:
        right = min(0, right)
    r = d.xmat[self.base]
    self.samples[self.n] = (
      self.n * self.dt * FPS, left, right, other, math.atan2(r[3], r[0]),
      math.atan2(-r[6], r[8]), r[8], *d.xpos[self.base],
    )
    self.n += 1

  def tick(self):
    return self.sim.tick(on_substep=self.observe)

  def result(self):
    return score_samples(self.samples[:self.n], self.sim.t == self.last)
