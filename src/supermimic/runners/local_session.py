"""Local simulation runs: finite-value checks, clip accounting and warm starts."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
  from supermimic.runners.supermimic_runner import SuperMimicRunner


def write_json(path: Path, value: dict) -> None:
  tmp = path.with_suffix(".tmp")
  tmp.write_text(
    json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
  )
  os.replace(tmp, path)


class LocalSession:
  """One offline run. Warm starts intentionally refill replay with fresh rollouts."""

  def __init__(
    self,
    directory: Path,
    fingerprint: str,
    resume: Path | None,
    *,
    gui: bool = False,
    resume_fingerprint: str | None = None,
    duration_s: float | None = None,
  ):
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s <= 0):
      raise ValueError("Training duration must be finite and positive")
    self.duration_s = duration_s
    self.directory = directory
    self.live = Path("/dev/shm") / (directory.name + ".npz") if gui else None
    self.last_frame = 0.0
    self.fingerprint = fingerprint
    # The parent can contain a validated prefix of the current motion set.
    self.resume_fingerprint = resume_fingerprint or fingerprint
    self.resume = resume
    self.updates = self.offset = self.past_updates = 0

  def bind(self, runner: SuperMimicRunner) -> None:
    self.runner = runner
    self.names = runner.motion.motion_names
    self.ends = runner.motion.motion_ends
    self.samples = torch.zeros_like(self.ends)
    self.wm_frames = torch.zeros_like(self.ends)
    self.policy_starts = torch.zeros_like(self.ends)
    self.ones = torch.ones_like(runner.motion_cmd.time_steps)
    self.optimizers = [
      *runner.world_model_learner.optimizers,
      *runner.policy_learner.actor_optimizers,
      *runner.policy_learner.critic_optimizers,
    ]
    self.networks = {
      "actor": runner.policy_learner.actor,
      "critic": runner.policy_learner.critic,
      "dynamics": runner._wm.dynamics,
    }
    if self.resume:
      saved = torch.load(self.resume, map_location=runner.device, weights_only=True)
      if (
        saved["fingerprint"] != self.resume_fingerprint
        or saved["task_id"] != runner.task_id
      ):
        raise ValueError("Checkpoint belongs to a different robot or motion set")
      runner._wm.load_bundle(saved["world_model"])
      for name in ("actor", "critic"):
        self.networks[name].load_state_dict(saved[name])
      for opt, state in zip(self.optimizers, saved["optimizers"], strict=True):
        opt.load_state_dict(state)
      self.offset = saved["step"]
      self.past_updates = saved["updates"]
      print(
        f"[B93] Restored step {self.offset}, {self.past_updates} updates and "
        f"{len(self.optimizers)} optimizers. Reinitializing replay and reset sampler."
      )
    # Live viewer reads the actual offset even on the first run from the bundle.
    write_json(self.directory / "start.json", {"step": self.offset})
    self.initial = {
      name: next(p for p in net.parameters() if p.ndim == 2).detach().clone()
      for name, net in self.networks.items()
    }
    self.start = time.monotonic()
    if self.duration_s is not None:
      print(f"[B93] Training time budget: {self.duration_s:g} seconds", flush=True)
    print("[B93] Local training:", self.directory, self.names, flush=True)

  def observe(self, frames: torch.Tensor) -> None:
    slots = torch.searchsorted(self.ends, frames, right=True)
    self.samples.scatter_add_(0, slots, self.ones)

  @torch.no_grad()
  def publish(self, step: int) -> None:
    """Publish one coherent pre-action state without touching simulator storage."""
    now = time.monotonic()
    if self.live is None or now - self.last_frame < 1 / 25:
      return
    self.last_frame = now
    sim = self.runner.env.unwrapped
    q = sim.sim.data.qpos.clone()
    q[:, :3] -= sim.scene.env_origins
    packed = torch.cat((q, self.runner.motion_cmd.time_steps[:, None].to(q.dtype)), -1)
    tmp = self.live.with_suffix(".partial")
    try:
      with tmp.open("wb") as out:
        np.savez(
          out,
          worlds=packed.cpu().numpy(),
          step=step + self.offset,
          updates=self.past_updates + self.updates,
          timestamp=time.time(),
        )
      os.replace(tmp, self.live)
    except OSError as exc:
      print(f"[B93] Live preview unavailable: {exc}", flush=True)
      self.live = None

  def count_batches(self, batches, *, policy: bool):
    """Count the clips actually consumed, including repeated replay samples."""
    counter = self.policy_starts if policy else self.wm_frames
    for batch in batches:
      frames = batch["motion_time"].reshape(-1).contiguous()
      slots = torch.searchsorted(self.ends, frames, right=True)
      counter.scatter_add_(0, slots, torch.ones_like(slots))
      yield batch

  def checkpoint(self, status: dict) -> None:
    for name, net in self.networks.items():
      if not torch.stack([p.detach().isfinite().all() for p in net.parameters()]).all():
        raise FloatingPointError(f"Nonfinite {name}, keeping previous checkpoint")
    path = self.directory / "latest.pt"
    tmp = path.with_suffix(".partial")
    torch.save(
      {
        "task_id": self.runner.task_id,
        "fingerprint": self.fingerprint,
        "step": status["step"],
        "updates": status["updates"],
        "world_model": self.runner._wm.bundle(),
        "actor": self.networks["actor"].state_dict(),
        "critic": self.networks["critic"].state_dict(),
        "optimizers": [o.state_dict() for o in self.optimizers],
      },
      tmp,
    )
    os.replace(tmp, path)
    if self.directory.parent.name == "logs" and self.directory.name.startswith("b93-"):
      marker = self.directory.parent / "B93-checkpoint.txt"
      marker.with_suffix(".tmp").write_text(self.directory.name + "\n")
      os.replace(marker.with_suffix(".tmp"), marker)
    print(f"[B93] Saved {path} at step {status['step']}", flush=True)

  def after_step(self, step: int, losses: dict) -> bool:
    r = self.runner
    # Check after a complete iteration, including optimizer updates. The clock
    # starts after loading the checkpoint and is reset for each new session.
    timed_out = (
      self.duration_s is not None and time.monotonic() - self.start >= self.duration_s
    )
    end = timed_out or step == r.cfg.max_iterations
    check = step in (1, 16, 32) or step % r.cfg.log_interval == 0
    if not (end or check or step % r.cfg.save_interval == 0):
      return False
    stop = (self.directory / "STOP").exists()
    metrics = {k: float(v) for k, v in losses.items()}
    if not all(math.isfinite(v) for v in metrics.values()):
      raise FloatingPointError(f"Nonfinite losses: {metrics}")
    delta = {}
    for name, net in self.networks.items():
      w = next(p for p in net.parameters() if p.ndim == 2)
      delta[name] = float((w.detach() - self.initial[name]).abs().max())
    sampled = dict(zip(self.names, self.samples.tolist(), strict=True))
    assert sum(sampled.values()) == step * r.env.num_envs
    status = {
      "state": "stopped" if stop else "finished" if end else "running",
      "step": self.offset + step,
      "target": self.offset + r.cfg.max_iterations,
      "updates": self.past_updates + self.updates,
      "samples_this_run": sum(sampled.values()),
      "per_clip": sampled,
      "wm_frames": dict(zip(self.names, self.wm_frames.tolist(), strict=True)),
      "policy_starts": dict(zip(self.names, self.policy_starts.tolist(), strict=True)),
      "elapsed_s": round(time.monotonic() - self.start, 2),
      "peak_gpu_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
      "weight_max_delta": delta,
      "losses": metrics,
      "timestamp": time.time(),
    }
    if self.duration_s is not None:
      status["duration_s"] = self.duration_s
      status["remaining_s"] = max(0.0, self.duration_s - status["elapsed_s"])
      if stop or end:
        reason = "stop" if stop else "duration" if timed_out else "iterations"
        status["end_reason"] = reason
        print(f"[B93] Ending run: {reason} at step {status['step']}", flush=True)
    if self.updates and (step == 32 or stop or end or step % r.cfg.save_interval == 0):
      self.checkpoint(status)
    write_json(self.directory / "status.json", status)
    with (self.directory / "history.jsonl").open("a") as f:
      f.write(json.dumps(status, allow_nan=False) + "\n")
    # Signal the curriculum layer to save its progress before the runner exits.
    return stop or timed_out
