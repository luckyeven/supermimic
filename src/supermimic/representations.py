"""Generalized-coordinate state and motion targets for the B93 world model."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking.mdp.commands import MotionLoader
  from mjlab.utils.forward_kinematics import ForwardKinematics

  from supermimic.sim_context import SimContext

from supermimic.utils.gencoord_helpers import (
  compute_gencoord_state,
  decompose_rep_state,
  infer_num_joints_from_state_dim,
  rep_state_dim_from_num_joints,
)
from supermimic.utils.helpers import quat_integrate, quat_to_rot6d


def create_representation(
  name: str,
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  actor_obs_mode: str,
) -> StateRepresentation:
  """Create a state representation wired up for training."""
  if name != "gencoord":
    raise ValueError(f"B93 requires gencoord, got {name!r}")
  num_joints = infer_num_joints_from_state_dim(full_state_dim)
  rep = GenCoordRepresentation(num_joints, default_joint_pos)
  rep.actor_obs_mode = actor_obs_mode
  if actor_obs_mode == "proprio":
    rep.register_buffer(
      "_proprio_noise_bounds",
      rep.proprio_noise_bounds(num_actions, default_joint_pos.device),
      persistent=False,
    )
  rep.dt = dt
  # Semi-implicit composition of `decimation` substeps under constant accel.
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  return rep


# ---------------------------------------------------------------------------
# Goal layout constants
# ---------------------------------------------------------------------------
# Reference-motion frames exposed in the goal window: a strided future window of
# NUM_GOAL_FRAMES frames spaced GOAL_FRAME_STRIDE motion steps apart. Motion runs
# at the control rate (one frame per env step, ~50 Hz / 0.02 s), so stride 5
# ≈ 0.1 s spacing and a ~0.9 s lookahead with 10 frames.
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5


PROPRIO_NOISE_HALF_WIDTHS: dict[str, float] = {
  "projected_gravity": 0.05,
  "base_ang_vel": 0.2,
  "joint_pos": 0.01,
  "joint_vel": 0.5,
  "actions": 0.0,
}


def _root_loss_blocks(aux_state: torch.Tensor) -> dict[str, torch.Tensor]:
  """World root position (3) and rotation (9) as squared-error channels.

  The rotation is scaled by sqrt(1/2) so a plain squared difference is
  0.5*||dR||_F^2 = 2(1 - cos theta) = theta^2 + O(theta^4): a nominal in radians.
  """
  rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
  return {"root_pos": aux_state[..., :3], "root_ori": rot * math.sqrt(0.5)}


def goal_window_indices(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  """Clamped windowed frame indices ``[t, t+stride, ..., t+(N-1)*stride]``, ``(E, N)``.

  Future offsets are clamped to the last frame of each env's current clip so the
  window never bleeds into the next concatenated clip — matching how the env
  advances ``motion_times``.
  """
  clip = torch.searchsorted(motion.motion_ends, motion_times, right=True)
  # Past-the-end guard: searchsorted returns numel() at the final frame.
  clip = clip.clamp(max=motion.motion_ends.numel() - 1)
  last_valid = motion.motion_ends[clip] - 1
  offsets = (
    torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
  )
  return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def motion_goal_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  """Windowed joint targets as the goal content, ``(E, N * 2J)`` — per frame
  ``[joint_pos(J), joint_vel(J)]``.
  """
  idx = goal_window_indices(motion, motion_times)
  frames = torch.cat([motion.joint_pos[idx], motion.joint_vel[idx]], dim=-1)
  return frames.reshape(frames.shape[0], -1)


def motion_anchor_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Motion anchor (the root) world pose ``(pos (E, N, 3), quat (E, N, 4))`` at
  the same windowed indices as :func:`motion_goal_window`.
  """
  idx = goal_window_indices(motion, motion_times)
  return motion.root_pos_w[idx], motion.root_quat_w[idx]


def pos_in_frame(
  frame_pos: torch.Tensor, frame_quat: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
  """Positions ``(E, N, 3)`` in the frame ``(E, 3)``/``(E, 4)``, as ``(E, N * 3)``."""
  inv = quat_inv(frame_quat)[:, None].expand(*pos.shape[:-1], 4)
  return quat_apply(inv, pos - frame_pos[:, None]).flatten(1)


def rot6d_in_frame(frame_quat: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
  """Rotations ``(E, N, 4)`` relative to the frame ``(E, 4)``, rot6d ``(E, N * 6)``."""
  rel = quat_mul(quat_inv(frame_quat)[:, None].expand_as(quat), quat)
  return quat_to_rot6d(rel).flatten(1)


def _assemble_goal(
  joints: torch.Tensor,
  pos: torch.Tensor,
  quat: torch.Tensor,
  aux_state: torch.Tensor,
  origin: Literal["robot", "reference"],
) -> torch.Tensor:
  root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
  frame = (root_pos, root_quat) if origin == "robot" else (pos[:, 0], quat[:, 0])
  anchor_pos = pos_in_frame(*frame, pos)
  return torch.cat([joints, anchor_pos, rot6d_in_frame(root_quat, quat)], dim=-1)


_compiled_assemble_goal = torch.compile(_assemble_goal)


class StateRepresentation(nn.Module, ABC):
  """Abstract base class for state representations.

  Owns the state-semantics methods (``represent``, ``apply_prediction``, etc.).

  Subclasses must set these instance attributes in ``__init__``:
    full_state_dim, rep_state_dim, prediction_dim

  And extend this class attribute to cover every key ``loss_blocks`` returns:
    LOSS_WEIGHT_CONFIG: dict[str, str]
  """

  full_state_dim: int
  rep_state_dim: int
  prediction_dim: int
  num_joints: int
  actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state"

  # Each channel group's nominal-error field on ``WorldModelLearnerCfg``. Every
  # representation scores the integrated root pose; subclasses add their own.
  LOSS_WEIGHT_CONFIG: dict[str, str] = {
    "root_pos": "nominal_error_root_pose_pos",
    "root_ori": "nominal_error_root_pose_ori",
  }

  substep_coeff: float = 1.0

  # ------------------------------------------------------------------
  # Abstract methods (must be implemented by subclasses)
  # ------------------------------------------------------------------

  @abstractmethod
  def represent(self, full_state: torch.Tensor) -> torch.Tensor: ...

  @abstractmethod
  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    """Extract auxiliary state [root_pos(3), root_quat(4)] from full state."""
    ...

  @abstractmethod
  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply prediction to produce next aux_state and next rep_state.

    Returns:
      (next_aux_state, next_rep_state)
    """
    ...

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    """Resolve the env lookups the representation reads."""
    ...

  @abstractmethod
  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    """``[joint_pos, joint_vel]`` in ``qj`` column order."""
    ...

  @abstractmethod
  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    joint_state: torch.Tensor,
    last_action: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    """Synthesize the sensor proprio from WM-predicted state and ``last_action``."""
    ...

  def proprio_obs_dim(self, num_actions: int) -> int:
    """Dim of the deploy-shape sensor proprio."""
    return sum(self.proprio_term_widths(num_actions))

  def proprio_term_widths(self, num_actions: int) -> list[int]:
    """Widths of ``[projected_gravity, base_ang_vel, joint_pos, joint_vel, actions]``,
    the sensor proprio in the order ``_sensor_actor_group`` concatenates it."""
    return [3, 3, self.num_joints, self.num_joints, num_actions]

  def proprio_noise_bounds(
    self, num_actions: int, device: torch.device | str
  ) -> torch.Tensor:
    """Per-dim uniform-noise half-widths matching the sensor proprio layout."""
    widths = self.proprio_term_widths(num_actions)
    halves = PROPRIO_NOISE_HALF_WIDTHS.values()
    return torch.cat(
      [torch.full((w,), h, device=device) for w, h in zip(widths, halves, strict=True)]
    )

  def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
    """Add per-dim uniform proprio jitter — the single noise site shared by the
    synthesized sensor and the real-sim / imagination history rings."""
    return obs + ((torch.rand_like(obs) * 2 - 1) * self._proprio_noise_bounds).detach()

  def compute_actor_sensor(
    self, rep_state: torch.Tensor, proprio: torch.Tensor, noisy: bool = False
  ) -> torch.Tensor:
    """Sensor-or-state half of the actor input (no goal): the sensor ``proprio``,
    jittered when ``noisy``, or in rep_state mode ``rep_state`` and ``proprio``'s
    action columns."""
    if self.actor_obs_mode == "rep_state":
      return torch.cat([rep_state, proprio[..., self.proprio_obs_dim(0) :]], dim=-1)
    return self.add_proprio_noise(proprio) if noisy else proprio

  def synth_actor_sensor(
    self,
    rep_state: torch.Tensor,
    joint_state: torch.Tensor,
    last_action: torch.Tensor,
    sim_ctx: torch.Tensor,
    noisy: bool = False,
  ) -> torch.Tensor:
    """Sensor-or-state half of the actor input synthesized from WM state: ``rep_state``
    and ``last_action`` in rep_state mode, else :meth:`compute_wm_obs`, jittered when
    ``noisy``."""
    if self.actor_obs_mode == "rep_state":
      return torch.cat([rep_state, last_action], dim=-1)
    proprio = self.compute_wm_obs(rep_state, joint_state, last_action, sim_ctx)
    return self.compute_actor_sensor(rep_state, proprio, noisy)

  # ------------------------------------------------------------------
  # Default implementations (may be overridden)
  # ------------------------------------------------------------------

  def compute_goal(
    self,
    motion: MotionLoader,
    motion_times: torch.Tensor,
    aux_state: torch.Tensor,
    origin: Literal["robot", "reference"],
  ) -> torch.Tensor:
    """Goal ``[joints, anchor_pos, anchor_ori]`` over the goal frames at
    ``motion_times`` for the robot at ``aux_state``, ``(E, N * (2J + 9))``.

    Per frame, ``joints`` is the reference ``[joint_pos, joint_vel]``, ``anchor_pos``
    the reference anchor position in the ``origin`` frame (the robot root, or the
    reference anchor at goal frame 0) and ``anchor_ori`` the reference anchor
    rotation relative to the robot root as rot6d.
    """
    pos, quat = motion_anchor_window(motion, motion_times)
    joints = motion_goal_window(motion, motion_times)
    return _compiled_assemble_goal(joints, pos, quat, aux_state, origin)

  @abstractmethod
  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-frame ``(pos, rot_mat, lin_vel, ang_vel)`` of the tracked bodies."""
    ...

  @abstractmethod
  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """The channel groups the state loss scores, keyed as ``LOSS_WEIGHT_CONFIG``.

    Whatever the blocks leave out is excluded from the loss.
    """
    ...


class GenCoordRepresentation(StateRepresentation):
  """Generalized-coordinate (joint-space) representation.

  Full state: [root_pos(3), root_quat(4), qj(N), root_lin_vel(3), root_ang_vel(3), vj(N)]
  Rep state:  [z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]
  Prediction: [Δv_b(3), Δw_b(3), Δvj(N)] — accel-level deltas in the current
  root frame; poses and derived channels are integrated analytically.
  """

  LOSS_WEIGHT_CONFIG = {
    **StateRepresentation.LOSS_WEIGHT_CONFIG,
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
  }

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__()
    self.num_joints = num_joints
    self.full_state_dim = 13 + 2 * num_joints
    self.rep_state_dim = rep_state_dim_from_num_joints(num_joints)
    self.prediction_dim = 6 + num_joints  # [Δv_b(3), Δw_b(3), Δvj(N)]
    self._default_joint_pos = default_joint_pos
    self.fk: ForwardKinematics  # set by bind

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    self.fk = env.command_manager.get_term("motion").motion.fk

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state.reshape(-1, self.full_state_dim)
    rep = compute_gencoord_state(flat)
    return rep.reshape(*full_state.shape[:-1], -1)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return full_state[..., :7]

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Semi-implicit joint-space integration of accel-level predictions.

    The network output is ``[Δv_b, Δw_b, Δvj]`` in the CURRENT root
    frame; ``qj`` integrates the joint velocities, the root pose
    integrates the twist, and ``z``/``g_b`` are derived from the
    integrated pose, so every prediction maps to a kinematically
    consistent state. Pose updates weight the delta by ``substep_coeff``
    to match how the sim composes its substeps; velocity states advance
    by the full delta.
    """
    N = self.num_joints
    c = self.substep_coeff
    _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + N]

    next_v_cur = v_b + dv_b  # next twist, expressed in the current root frame
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(next_root_quat, world_down)

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
      dim=-1,
    )
    return next_aux, next_rep

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    # z, g_b and the root twist all follow from the integrated root pose.
    _, _, _, _, joint_pos, joint_vel = decompose_rep_state(rep_state)
    return {
      **_root_loss_blocks(aux_state),
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
    }

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    pos, quat, lin_vel, ang_vel = self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    return pos, matrix_from_quat(quat), lin_vel, ang_vel

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    _, _, _, _, qj, vj = decompose_rep_state(rep_state)
    return torch.cat([qj, vj], dim=-1)

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    joint_state: torch.Tensor,
    last_action: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    del sim_ctx
    _, g_b, _, w_b, _, _ = decompose_rep_state(rep_state)
    qj, vj = joint_state.chunk(2, dim=-1)
    return torch.cat([g_b, w_b, qj - self._default_joint_pos, vj, last_action], dim=-1)
