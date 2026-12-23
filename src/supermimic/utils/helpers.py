"""Shared observation and rotation utilities."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_mul


def extract_action_scale_offset(env: object) -> tuple[torch.Tensor, torch.Tensor]:
  """Extract action scale and default offset from an env's action manager.

  Returns 1-D tensors (squeezed to a single row if batched).
  """
  action_manager = env.unwrapped.action_manager
  action_term = action_manager.get_term(action_manager.active_terms[0])
  device = env.unwrapped.device
  scale = action_term.scale.to(device).float()
  if scale.dim() > 1:
    scale = scale[0:1]
  offset = action_term._offset.to(device).float()
  if offset.dim() > 1:
    offset = offset[0:1]
  return scale, offset


def small_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """``a @ b`` without TF32 rounding, fusable by ``torch.compile``."""
  return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def rotation_error_magnitude(mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
  """Angular distance between two rotation matrices, in radians.

  The clamp keeps ``cos_angle`` away from the ±1 acos singularity so the
  gradient stays finite for identical or 180°-apart inputs.

  Args:
    mat1: (..., 3, 3) rotation matrix
    mat2: (..., 3, 3) rotation matrix

  Returns:
    (...,) angle in radians
  """
  # trace(R1^T R2) via element-wise product (avoids materializing R1^T R2)
  tr = torch.sum(mat1 * mat2, dim=(-2, -1))
  cos_angle = torch.clamp((tr - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)
  return torch.acos(cos_angle)


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
  """Convert quaternions to 6D rotation representation (first two columns of rotation matrix)."""
  mat = matrix_from_quat(quat)  # (..., 3, 3)
  return mat[..., :2].flatten(-2, -1)  # (..., 6)


def unpack_obs_dims(obs: object) -> tuple[int, int]:
  """Extract full_state and goal dimensions from observations.

  Handles both TensorDict (keyed) and raw tensor observations.
  """
  state_obs = obs["full_state"] if hasattr(obs, "keys") else obs
  goal_obs = obs["goal"] if hasattr(obs, "keys") else obs
  return state_obs.shape[-1], goal_obs.shape[-1]


def quat_integrate(
  quat: torch.Tensor, ang_vel: torch.Tensor, dt: float
) -> torch.Tensor:
  """Integrate quaternion by angular velocity over dt (axis-angle method).

  Args:
    quat: (..., 4) current quaternion (w, x, y, z)
    ang_vel: (..., 3) angular velocity in world frame
    dt: time step

  Returns:
    (..., 4) next quaternion, normalized
  """
  omega = ang_vel * dt
  norm_sq = (omega * omega).sum(dim=-1, keepdim=True)
  norm_safe = torch.sqrt(norm_sq + 1e-8)
  half_angle = norm_safe / 2
  axis = omega / norm_safe
  delta_q = torch.cat([torch.cos(half_angle), torch.sin(half_angle) * axis], dim=-1)
  q_next = quat_mul(delta_q, quat)
  return q_next / torch.norm(q_next, dim=-1, keepdim=True)
