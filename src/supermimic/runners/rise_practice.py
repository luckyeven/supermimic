"""Balanced B93 resets for 64 motions, including the fine-v1 rise curriculum."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from supermimic.runners.local_session import LocalSession, write_json

# Frames relative to the common prone start. Negative values target the rolls.
FINE_STAGES = (
  348,
  330,
  310,
  296,
  284,
  272,
  260,
  250,
  240,
  229,
  221,
  213,
  211,
  209,
  207,
  205,
  203,
  201,
  198,
  195,
  192,
  189,
  186,
  183,
  180,
  176,
  172,
  168,
  164,
  160,
  156,
  154,
  145,
  136,
  124,
  113,
  103,
  84,
  64,
  48,
  30,
  15,
  0,
  -20,
  -41,
  -65,
  -98,
  -130,
  -148,
)
NAMES = ("rise-front", "rise-right", "rise-left")
# Fractions of resets, not fractions of training frames. Full starts are
# balanced by length so a 95-frame clip can compete with a 908-frame clip.
BALANCED_MIX = {
  "rise": 0.05,
  "spin": 0.06,
  "uniform": 0.23,
  "full": 0.34,
  "adaptive": 0.32,
}
BALANCED_PHASES = ("full", "approach", "lead_in", "push", "flight", "landing")
BALANCED_BANDS = ((0, 1), (1, 45), (45, 65), (71, 82), (82, 118), (118, 150))
BALANCED_SPIN_CDF = (0.30, 0.45, 0.75, 0.80, 0.90)


class RisePractice:
  """Each motion advances independently. Never count mid-clip starts as full wins."""

  def __init__(
    self,
    cmd,
    term,
    path: Path,
    resume=None,
    checkpoint_step=0,
  ):
    self.cmd = cmd
    self.term = term
    self.path = path
    self.dev = cmd.time_steps.device
    ends = cmd.motion.motion_ends
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    self.all_starts = starts
    self.span = (ends - starts - 1).clamp(min=1)
    indices = [cmd.motion.motion_names.index(name) for name in NAMES]
    self.first = starts[indices]
    self.end = ends[indices]
    lengths = tuple((self.end - self.first).tolist())
    self.common_length = lengths[0]
    if lengths != (386, 534, 534) or len(ends) != 64:
      raise ValueError("Balanced resets require the full 64-motion B93 library")
    stages = FINE_STAGES
    self.mix = BALANCED_MIX
    self.full_tag = torch.full_like(cmd.time_steps, -1)
    self.full_count = torch.zeros_like(ends)
    self.full_wins = torch.zeros_like(ends)
    self.recent_count = torch.zeros_like(ends, dtype=torch.float32)
    self.recent_misses = torch.zeros_like(self.recent_count)
    self.full_prior = (self.span.float() + 1).reciprocal()
    self._update_distribution()
    spin = cmd.motion.motion_names.index("show-spin")
    if int(ends[spin] - starts[spin]) != 200:
      raise ValueError("Unexpected spin duration")
    self.spin_phases = BALANCED_PHASES
    self.spin_offset = starts[spin]
    self.spin_starts = torch.tensor(BALANCED_BANDS, device=self.dev) + starts[spin]
    self.spin_cdf = torch.tensor(BALANCED_SPIN_CDF, device=self.dev)
    self.spin_tag = torch.full_like(cmd.time_steps, -1)
    self.spin_count = ends.new_zeros(len(self.spin_phases))
    self.spin_wins = torch.zeros_like(self.spin_count)
    self.stalls = torch.zeros_like(self.first)
    self.limits = torch.tensor(
      [stages.index(0), len(stages) - 1, len(stages) - 1], device=self.dev
    )
    self.points = torch.tensor(stages, device=self.dev)
    self.level = torch.zeros_like(self.first)
    if resume is not None:
      last = Path(resume).parent / "rise_practice.json"
      if last.is_file():
        state = json.loads(last.read_text())
        # The latest progress note can be newer than a checkpoint after a crash.
        if state.get("step") == checkpoint_step and state.get("clips") == list(NAMES):
          if state.get("schedule") != "fine-v1":
            raise ValueError("Expected fine-v1 practice progress")
          self.stalls.copy_(torch.tensor(state["stalls"], device=self.dev))
          self.level.copy_(torch.tensor(state["level"], device=self.dev))
        if ((self.level < 0) | (self.level > self.limits)).any():
          raise ValueError("Invalid practice progress")
    self.attempts = torch.zeros_like(self.first)
    self.finishes = torch.zeros_like(self.first)
    self.episode_clip = torch.full_like(cmd.time_steps, -1)
    self.episode_level = torch.full_like(cmd.time_steps, -1)
    self.sample_normal = cmd._sample_bins
    cmd._sample_bins = self.sample

  def _update_distribution(self):
    # Eight virtual successes damp noise in rare clips. Cap the multiplier
    # at 3 and leave every clip eligible even when it never fails.
    weights = self.full_prior * (1 + 2 * self.recent_misses / (8 + self.recent_count))
    cdf = weights.cumsum(0)
    self.full_cdf = (cdf / cdf[-1])[:-1].contiguous()

  def sample(self, ids, probs):
    # mjlab resets command before clearing the termination buffers. The first
    # reset (and any non-curriculum episode) has tag -1 and is never scored.
    old = self.episode_clip[ids]
    index = old.clamp(min=0)
    valid = (
      (old >= 0) & (self.episode_level[ids] == self.level[index]) & self.term.dones[ids]
    )
    win = valid & self.term.get_term("motion_end")[ids] & ~self.term.terminated[ids]
    self.attempts.scatter_add_(0, index, valid.long())
    self.finishes.scatter_add_(0, index, win.long())
    band = self.spin_tag[ids]
    done = (band >= 0) & self.term.dones[ids]
    clean = done & self.term.get_term("motion_end")[ids] & ~self.term.terminated[ids]
    self.spin_count.scatter_add_(0, band.clamp_min(0), done.long())
    self.spin_wins.scatter_add_(0, band.clamp_min(0), clean.long())
    old_slot = self.full_tag[ids]
    complete = (old_slot >= 0) & self.term.dones[ids]
    passed = (
      complete & self.term.get_term("motion_end")[ids] & ~self.term.terminated[ids]
    )
    self.full_count.scatter_add_(0, old_slot.clamp_min(0), complete.long())
    self.full_wins.scatter_add_(0, old_slot.clamp_min(0), passed.long())
    self.sample_normal(ids, probs)
    pick = torch.randint(3, (len(ids),), device=self.dev)
    level = self.level[pick]
    draw = torch.rand(len(ids), device=self.dev)
    rise = self.mix["rise"]
    extra = self.mix["spin"]
    uniform_fraction = self.mix["uniform"]
    focus = draw < rise
    slot = torch.randint(len(self.span), (len(ids),), device=self.dev)
    uniform = (
      self.all_starts[slot]
      + (self.span[slot] * torch.rand(len(ids), device=self.dev)).long()
    )
    self.cmd.time_steps[ids] = torch.where(
      (draw >= rise + extra) & (draw < rise + extra + uniform_fraction),
      uniform,
      self.cmd.time_steps[ids],
    )
    lo = rise + extra + uniform_fraction
    full = (draw >= lo) & (draw < lo + self.mix["full"])
    slot = torch.searchsorted(self.full_cdf, torch.rand(len(ids), device=self.dev))
    self.full_tag[ids] = torch.where(full, slot, -1)
    frame = self.cmd.time_steps[ids]
    # Rehearse the physical lead-in when adaptive/uniform resets land at
    # takeoff. The dedicated push bin below still tests cold starts.
    relative = frame - self.spin_offset
    frame = torch.where((relative >= 71) & (relative < 82), frame - 26, frame)
    self.cmd.time_steps[ids] = torch.where(full, self.all_starts[slot], frame)
    spin = (draw >= rise) & (draw < rise + extra)
    band = torch.searchsorted(self.spin_cdf, torch.rand(len(ids), device=self.dev))
    lo, hi = self.spin_starts[band].unbind(-1)
    spin_frame = lo + ((hi - lo) * torch.rand(len(ids), device=self.dev)).long()
    self.spin_tag[ids] = torch.where(spin, band, -1)
    self.cmd.time_steps[ids] = torch.where(spin, spin_frame, self.cmd.time_steps[ids])
    # Rehearse the easier neighbour (15%) and probe the harder one (15%).
    # These are not credited to the current stage.
    near = torch.rand(len(ids), device=self.dev)
    level = torch.minimum(
      (level + (near < 0.15).long() - (near > 0.85).long()).clamp_min(0),
      self.limits[pick],
    )
    start = self.end[pick] - self.common_length + self.points[level]
    self.episode_clip[ids] = torch.where(focus, pick, -1)
    self.episode_level[ids] = level
    self.cmd.time_steps[ids] = torch.where(focus, start, self.cmd.time_steps[ids])

  def update(self, step):
    enough = self.attempts >= 64
    advance = (
      enough & (self.finishes * 5 >= 4 * self.attempts) & (self.level < self.limits)
    )
    data = {
      "step": step,
      "clips": list(NAMES),
      "tested_level": self.level.tolist(),
      "episodes": self.attempts.tolist(),
      "end_without_fall": self.finishes.tolist(),
      "note": "Training-only suffix statistics. Test from frame zero separately.",
    }
    struggling = self.finishes * 4 < self.attempts
    self.stalls = torch.where(
      enough, (self.stalls + 1) * struggling.long(), self.stalls
    )
    retreat = (self.stalls >= 2) & (self.level > 0)
    self.level -= retreat.long()
    self.stalls[retreat] = 0
    data.update(
      schedule="fine-v1",
      stalls=self.stalls.tolist(),
      spin_phases=list(self.spin_phases),
      spin_episodes=self.spin_count.tolist(),
      spin_end_without_fall=self.spin_wins.tolist(),
      window_note="Rise counts accumulate to 64 or more attempts. Spin bins reset each report.",
    )
    self.spin_count.zero_()
    self.spin_wins.zero_()
    # A disjoint log window, for the from-frame-zero branch only. Do not
    # confuse these training counts with the independent rollout tests.
    data["full_library"] = {
      k: [n, ok]
      for k, n, ok in zip(
        self.cmd.motion.motion_names,
        self.full_count.tolist(),
        self.full_wins.tolist(),
        strict=True,
      )
    }
    self.recent_count.mul_(0.95).add_(self.full_count)
    self.recent_misses.mul_(0.95).add_(self.full_count - self.full_wins)
    self._update_distribution()
    self.full_count.zero_()
    self.full_wins.zero_()
    self.level += advance.long()
    self.attempts[enough] = 0
    self.finishes[enough] = 0
    data["level"] = self.level.tolist()
    data["next_start_frames"] = (
      self.end - self.first - self.common_length + self.points[self.level]
    ).tolist()
    write_json(self.path, data)
    with self.path.with_suffix(".jsonl").open("a", encoding="utf8") as history:
      history.write(json.dumps(data) + "\n")


class BalancedSession(LocalSession):
  """Persist the rise curriculum alongside the local actor and critic."""

  def bind(self, runner):
    super().bind(runner)
    self.practice = RisePractice(
      runner.motion_cmd,
      runner.env.unwrapped.termination_manager,
      self.directory / "rise_practice.json",
      self.resume,
      self.offset,
    )

  def after_step(self, step, losses):
    stop = super().after_step(step, losses)
    if stop or step == 1 or step % 100 == 0 or step == self.runner.cfg.max_iterations:
      self.practice.update(step + self.offset)
    return stop
