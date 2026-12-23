"""F07 final jump. Training uses the 50 Hz pose stream, not Play's 400 Hz
acceptance test. The actor gets no privileged observations or extra inputs.
"""

import itertools
import math
from typing import NamedTuple

import torch


def smooth(e):
  # A linear tail still gives a useful derivative if a jump is missing.
  return (e.square() + .16).sqrt() - .4


class LaunchPhysics:
  """Centroidal quantities for the tracked links using nominal MJCF inertias.

  Positions and velocities are link origins. Include both spin and orbital
  momentum about the instantaneous whole-body COM, in world coordinates.
  """

  def __init__(self, model, names, device):
    import mujoco
    import numpy as np

    by_name = {model.body(i).name.split("/")[-1]: i for i in range(1, model.nbody)}
    ids = [by_name[n] for n in names]
    if len(set(ids)) != len(ids) or len(ids) != len(names):
      raise ValueError("Expected distinct B93 link inertias")
    local = []
    for i in ids:
      q = np.empty(9)
      mujoco.mju_quat2Mat(q, model.body_iquat[i])
      r = q.reshape(3, 3)
      local.append((r * model.body_inertia[i]) @ r.T)

    def tensor(a):
      return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float32)

    self.mass = tensor(model.body_mass[ids])
    self.fraction = self.mass / self.mass.sum()
    self.offset = tensor(model.body_ipos[ids])
    self.inertia = tensor(local)

  def centroidal(self, pos, rot, v, omega):
    offset = (rot * self.offset[:, None, :]).sum(-1)
    p = pos + offset
    vel = v + torch.linalg.cross(omega, offset)
    center = (p * self.fraction[:, None]).sum(1)
    vz = (vel[..., 2] * self.fraction).sum(1)
    rel = p - center[:, None, :]
    orbit = self.mass * (rel[..., 0]*vel[..., 1] - rel[..., 1]*vel[..., 0])
    local_w = (rot * omega.unsqueeze(-1)).sum(-2)
    local_l = (self.inertia * local_w.unsqueeze(-2)).sum(-1)
    spin = (rot[..., 2, :] * local_l).sum(-1)
    return torch.stack((center[:, 2], vz, (orbit + spin).sum(1)), dim=-1)


class TurnState(NamedTuple):
  frame: torch.Tensor
  front: torch.Tensor
  clearance: torch.Tensor
  launched: torch.Tensor
  landed: torch.Tensor
  angle: torch.Tensor
  target: torch.Tensor
  reverse: torch.Tensor
  air_time: torch.Tensor
  invalid: torch.Tensor

  def passed(self):
    # Conservative auxiliary count for full training episodes. Only the
    # independent substep evaluator is used to qualify a checkpoint.
    return (
      self.landed & ~self.invalid
      & (self.angle >= math.tau) & (self.angle <= math.radians(380))
      & (self.reverse <= math.radians(6))
      & (self.air_time >= .30) & (self.air_time <= .78)
    )


def sole_corners(model, device):
  """Use all four collision boxes per foot, including offsets and toe-out."""
  import mujoco
  import numpy as np

  signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
  points = []
  for side in "LR":
    for k in range(4):
      key = f"{side}_FOOT_c{k}"
      g, = (model.geom(i) for i in range(model.ngeom)
            if model.geom(i).name.split("/")[-1] == key)
      link = model.body(int(g.bodyid[0])).name.split("/")[-1]
      if int(g.type[0]) != mujoco.mjtGeom.mjGEOM_BOX or link != f"{side}_FOOT":
        raise ValueError(f"Cannot infer sole clearance from {key} on {link}")
      r = np.empty(9)
      mujoco.mju_quat2Mat(r, g.quat)
      points.append((signs * g.size) @ r.reshape(3, 3).T + g.pos)
  return torch.as_tensor(np.array(points), device=device, dtype=torch.float32).view(2, 32, 3)


class AirTurn:
  """Signed incremental rotation in a single flight, shared by both rollouts."""

  def __init__(self, start, feet, model, names, reference):
    self.start = start
    self.feet = feet
    self.corners = sole_corners(model, feet.device)
    ref_pos, ref_rot, _, _ = reference
    sole = self.heights(ref_pos, ref_rot)
    z = sole.amin(-1)
    self.physics = LaunchPhysics(model, names, feet.device)
    launch = self.physics.centroidal(*reference)
    # Spread the reference's very late peak over the double-support interval.
    # Never inject force, angular velocity or a new state at takeoff.
    vz = launch[188, 1].clone()
    lz = launch[188:211, 2].mean()
    if not (1.9 < float(vz) < 3.1 and 27 < float(lz) < 45):
      raise ValueError(f"Check F07 units/link order: takeoff vz={vz}, Lz={lz}")
    ramp = torch.linspace(0., 1., 11, device=feet.device)
    launch[178:189, 2] = lz * ramp.square() * (3 - 2*ramp)
    launch[179:188, 1] = torch.maximum(launch[179:188, 1], vz * ramp[1:-1].square())
    self.launch = torch.cat((launch, sole), dim=-1)
    # In-place updates let a captured CUDA graph see the current stage.
    self.gains = z.new_tensor([1., .65, .60])
    # Teach a slight margin over 360 and finish one frame before touchdown.
    # Keep the original measured targets for initial heading and the salute.
    vec = ref_rot[187:216, 0, :2, 0]
    x, y = vec.unbind(-1)
    delta = torch.atan2(x[:-1]*y[1:] - y[:-1]*x[1:], (vec[:-1]*vec[1:]).sum(-1))
    if abs(float(delta.sum()) - math.tau) > .01:
      raise ValueError("F07 reference no longer turns +360 degrees")
    phase = torch.nn.functional.interpolate(
      torch.cat((x.new_zeros(1), delta.cumsum(0))).view(1, 1, -1),
      size=28, mode="linear", align_corners=True,
    ).flatten() * (368 / 360)
    angle = torch.zeros_like(z)
    angle[187:215] = phase
    angle[215:] = phase[-1]
    step = angle.diff(prepend=angle[:1])
    # Body rate guides the push before flight. No planted rotation is
    # credited to the physical integral, even if this rate is on target.
    rate = 25 * (step + step.roll(-1))
    rate[185:187] = rate[187] * rate.new_tensor([.28, .65])
    angle[215:] = 0
    self.ref = torch.stack((angle.cos(), angle.sin(), step, rate, z), dim=1)

  def heights(self, pos, rot):
    along_z = rot[:, self.feet, 2, :].unsqueeze(2)
    low = (along_z * self.corners).sum(-1).amin(-1)
    return pos[:, self.feet, 2] + low

  def drive_cost(self, t, bodies, sole, idx):
    """Reward loading both feet, pushing through stance and carrying Lz.

    These errors stay differentiable even when a toe brushes the floor and
    ends the strict rotation integral. A tucked pelvis alone cannot earn lift.
    """
    h, vz, lz = self.physics.centroidal(*bodies).unbind(-1)
    ref = self.launch[idx]
    load = (t >= 175) & (t <= 185)
    drive = (t >= 179) & (t <= 194)
    flight = (t >= 188) & (t <= 214)
    moment = (t >= 179) & (t <= 213)
    # No need to reproduce the exact balance of heel vs toe support.
    feet = smooth((sole - ref[:, 3:]) / .038).mean(-1)
    equal = smooth((sole[:, 0] - sole[:, 1]) / .045)
    clearance = smooth((ref[:, 3:].clamp(0., .18) - sole).relu() / .065).mean(-1)
    push = (
      (.38 * feet + .16 * equal) * load
      + .88 * smooth((vz - ref[:, 1]) / 1.05) * drive
      + .46 * smooth((h - ref[:, 0]) / .125) * ((t >= 176) & (t <= 208))
      + .65 * clearance * flight
    )
    twist = smooth((lz - ref[:, 2]) / 20.) * moment * (1.05 + .45 * drive)
    # Independent soft caps prevent a yaw deficit from drowning out takeoff.
    return self.gains[0] * (2.3*push / (2.3 + push)) + self.gains[1] * (
      2.0*twist / (2.0 + twist)
    )

  def evaluate(self, times, bodies, prev):
    """No summing hops or angular speed. A replay rollout starting midair
    tracks only its own increments. It can never earn a full-episode pass.
    """
    pos, rot, _, omega = bodies
    t = times - self.start
    front = rot[:, 0, :2, 0]
    upright = rot[:, 0, 2, 2]
    sole = self.heights(pos, rot)
    z = sole.amin(-1)
    idx = t.clamp(0, self.ref.shape[0] - 1)
    target = self.ref[idx]
    step, rate, z_ref = target[:, 2:].unbind(-1)
    # Signed angle of consecutive projected forward vectors. Avoid atan2(0,0)
    # in other motions, including the three inverted somersaults.
    if prev is None:
      zero = torch.zeros_like(z)
      no = torch.zeros_like(t, dtype=torch.bool)
      prev = TurnState(t, front, z.detach(), no, no, zero, zero, zero, zero, no)
    active = (t >= 179) & (t <= 293) & (prev.frame + 1 == t)
    u, v = prev.front.unbind(-1)
    x, y = front.unbind(-1)
    ok = (upright > .60) & (u.square() + v.square() > .30) & active
    d = torch.atan2(torch.where(ok, u*y - v*x, 0.), torch.where(ok, u*x + v*y, 1.))
    # Interpolate the toe-off/contact fractions without large derivatives
    # at a grazing contact. Clearance has a separate differentiable loss.
    h = z.detach()
    h = torch.where(h.abs() <= 1e-6, 0., h)
    was_air, air = prev.clearance > 0, h > 0
    switch = was_air != air
    fraction = torch.where(
      switch, torch.maximum(prev.clearance, h) / (prev.clearance - h).abs().clamp_min(1e-7),
      air.float(),
    )
    launch = active & ~prev.launched & ~was_air & air & (t <= 197)
    # An imagined segment may begin in flight. Seal this segment on its
    # first contact too, and never let that partial start qualify as a jump.
    partial = active & ~prev.launched & was_air & (t >= 188)
    launched = active & (prev.launched | launch | partial)
    touch = launched & ~prev.landed & ~air
    landed = launched & (prev.landed | touch)
    live = launched & ~prev.landed
    portion = fraction * live
    delta = d * portion
    angle = prev.angle * active + delta
    goal = (prev.target + step) * active
    reverse = prev.reverse * active + (-delta).relu()
    air_time = prev.air_time * active + portion * .02
    invalid = active & (
      prev.invalid | partial | (live & ~ok) | (angle > math.radians(380))
      | (touch & (((t - 215).abs() > 10) | (x < .90)))
      | (~prev.launched & (t >= 181) & ~was_air & (u < .92))
    )
    state = TurnState(t, front, h, launched, landed, angle, goal, reverse, air_time, invalid)
    # Linear tails retain a useful direction gradient at zero spin. The
    # accumulated deficit remains after landing: spinning on the floor,
    # returning to the start heading or bouncing cannot pay it down.
    airborne = (t >= 188) & (t <= 214)
    spin = omega[:, 0, 2]
    heading = (front - target[:, :2]).square().sum(-1)
    cost = (
      .44 * smooth((spin - rate) / 7.)
      + .17 * heading
      + .50 * smooth((angle - goal) / math.pi)
      + .27 * smooth((z_ref.clamp(0., .12) - z).relu() / .07) * airborne
      + .18 * smooth((-spin).relu() / 4.) * airborne
      + .15 * smooth(d * (1 - fraction) * 8.) * active
      + .32 * (.90 - upright).relu()
    )
    rotation = (cost * (2.4 / (2.4 + cost))) * ((t >= 179) & (t <= 225))
    return self.drive_cost(t, bodies, sole, idx) + self.gains[2] * rotation, state
