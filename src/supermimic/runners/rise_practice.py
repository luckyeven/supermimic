"""Balanced B93 resets across the loaded library, including the fine-v1 rise curriculum."""

from __future__ import annotations

import json
import time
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
# A separate branch keeps complete roll-to-stand attempts in the replay buffer
# even if the suffix curriculum moves back a stage. Only frame-zero starts count
# towards full_library. The lead-in branch starts before hand/toe loading.
RECOVERY_MIX = {
  "rise": 0.03,
  "rise_full": 0.055,
  "rise_lead": 0.035,
  "spin": 0.05,
  "uniform": 0.20,
  "full": 0.33,
  "adaptive": 0.30,
}
RECOVERY_ACTOR_LR = 8e-5
FLIP_ACTOR_LR = 5e-5
FLIP_MIX = {
  "rise": 0.02, "rise_full": 0.04, "rise_lead": 0.02, "spin": 0.05,
  "uniform": 0.08, "full": 0.18, "adaptive": 0.10, "flip": 0.15, "combo": 0.36,
}
# Half-open start intervals for full clips, lead-in, drive, turnover and
# landing practice. Late starts do not count as full completions.
FLIP_CDF = (0.42, 0.65, 0.81, 0.89)
# Starts for F07. Sample before each rebound so the controller must learn
# the incoming speed as well as the next takeoff. Only bin 0 is scored whole.
COMBO_BANDS = (
  (0, 1), (45, 75), (90, 109), (125, 143), (150, 164), (164, 173),
  (173, 177), (177, 181), (181, 185), (195, 207),
)
COMBO_CDF = (
  (.10, .12, .14, .16, .20, .33, .66, .91, .99),
  (.16, .18, .20, .23, .31, .48, .72, .88, .96),
  (.40, .45, .51, .60, .69, .82, .91, .96, .99),
)
# Clock deadlines blend earlier starts back in even if turn progress stalls.
# A budget transition never qualifies a checkpoint as successful.
TURN_STAGES = (
  dict(name="push", gains=(1.20, .90, .55), replay=(171, 181, .22), deadline=.20),
  dict(name="twist", gains=(.93, 1.30, 1.05), replay=(174, 185, .20), deadline=.56),
  dict(name="chain", gains=(.88, 1.12, 1.), replay=(159, 182, .12), deadline=1.),
)
FLIP_BANDS = {
  "F01": ((0, 1), (28, 48), (48, 58), (65, 78), (86, 106)),
  "F02": ((0, 1), (38, 57), (57, 69), (73, 85), (88, 105)),
  "F03": ((0, 1), (34, 53), (53, 64), (65, 71), (80, 94)),
  "F04": ((0, 1), (38, 56), (56, 66), (67, 73), (82, 97)),
  "F05": ((0, 1), (21, 39), (40, 59), (70, 89), (93, 120)),
  "F06": ((0, 1), (21, 39), (40, 59), (70, 89), (93, 120)),
}
LEAD_FRAMES = (1, 76)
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
    recovery=False,
    flips=False,
    turn_cost=None,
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
    if lengths != (386, 534, 534) or len(ends) != len(cmd.motion.motion_names):
      raise ValueError("Unexpected rise lengths or inconsistent motion index")
    stages = FINE_STAGES
    self.mix = FLIP_MIX if flips else RECOVERY_MIX if recovery else BALANCED_MIX
    self.recovery = recovery or flips
    self.flips = flips
    if flips:
      self.turn_cost = turn_cost
      self.combo_finished = ends.new_zeros(())
      self.flip_slots = torch.tensor(
        [cmd.motion.motion_names.index(k) for k in FLIP_BANDS], device=self.dev
      )
      self.flip_bands = torch.tensor(
        list(FLIP_BANDS.values()), device=self.dev
      )
      self.flip_cdf = torch.tensor(FLIP_CDF, device=self.dev)
      self.flip_prior = torch.tensor([1., 1., 1.6, 1.8, 1.3, 1.6], device=self.dev)
      self.combo_slot = cmd.motion.motion_names.index("F07")
      self.combo_bands = torch.tensor(COMBO_BANDS, device=self.dev)
      self.combo_starts = ends.new_zeros(len(COMBO_BANDS))
      self.combo_entry = torch.full_like(cmd.time_steps, -1)
      self.turn_counts = ends.new_zeros(4)
      self.turn_policy = ends.new_zeros(2)
      self.stage = 0
      self.advance_windows = 0
      if resume:
        saved_path = Path(resume).parent / "rise_checkpoint.json"
        if saved_path.exists():
          saved = json.loads(saved_path.read_text(encoding="utf8"))
          if saved.get("step") == checkpoint_step:
            self.stage = int(saved.get("f07_stage_v4", 0))
      self.set_stage(self.stage)
    self.rise_slots = torch.tensor(indices, device=self.dev)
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
      last = Path(resume).parent / "rise_checkpoint.json"
      if not last.is_file():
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

  def set_stage(self, stage):
    self.stage = stage
    phase = TURN_STAGES[stage]
    self.combo_cdf = torch.tensor(COMBO_CDF[stage], device=self.dev)
    gains = self.turn_cost.turn.gains
    gains.copy_(gains.new_tensor(phase["gains"]))
    self.advance_windows = 0
    print(f"[B93] F07 practice: {phase}", flush=True)

  def focus_policy(self, buffer, batches):
    first, end, quota = TURN_STAGES[self.stage]["replay"]
    start = self.turn_cost.turn.start
    for batch in batches:
      batch = buffer.focus_starts(batch, start + first, start + end, int(len(batch)*quota))
      t = batch["motion_time"] - start
      self.turn_policy[0].add_(((t >= first) & (t < end)).sum())
      self.turn_policy[1].add_(len(batch))
      yield batch

  def turn_report(self, progress):
    phase = TURN_STAGES[self.stage]
    n, lift, twist, full = self.turn_counts.tolist()
    report = dict(
      stage=phase["name"], budget_fraction=round(progress, 5),
      sampled_starts_in_band_and_total=self.turn_policy.tolist(),
      attempts_from_at_most_180=n, flight_240ms=lift, net_240deg=twist,
      landed_360_proxy=full, next_stage=phase["name"],
    )
    self.turn_policy.zero_()
    self.turn_counts.zero_()
    if self.stage < 2:
      good = lift >= .45*n if self.stage == 0 else twist >= .20*n
      self.advance_windows = self.advance_windows + 1 if n >= 40 and good else 0
      if self.advance_windows >= 4 or progress >= phase["deadline"]:
        report["transition"] = "practice_progress" if self.advance_windows >= 4 else "budget"
        self.set_stage(self.stage + 1)
        report["next_stage"] = TURN_STAGES[self.stage]["name"]
    return report

  def _update_distribution(self):
    # Eight virtual successes damp noise in rare clips. Cap the multiplier
    # at 3 and leave every clip eligible even when it never fails.
    weights = self.full_prior * (1 + 2 * self.recent_misses / (8 + self.recent_count))
    cdf = weights.cumsum(0)
    self.full_cdf = (cdf / cdf[-1])[:-1].contiguous()
    if self.flips:
      # Use whole-clip attempts, never mid-air starts, to prioritize misses.
      misses = self.recent_misses[self.flip_slots]
      trials = self.recent_count[self.flip_slots]
      cdf = (self.flip_prior * (1 + misses / (8 + trials))).cumsum(0)
      self.flip_clip_cdf = (cdf / cdf[-1])[:-1].contiguous()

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
    if self.flips:
      is_combo = old_slot == self.combo_slot
      self.combo_finished.add_((passed & is_combo).sum())
      turn = self.turn_cost.physical_turn
      turn_ok = self.turn_cost.finish_turn(ids)
      if turn is not None:
        entry = self.combo_entry[ids]
        trial = (entry >= 0) & (entry <= 180) & self.term.dones[ids]
        lift = trial & turn.landed[ids] & (turn.air_time[ids] >= .24)
        twist = lift & ~turn.invalid[ids] & (turn.angle[ids] >= 4.188790205)
        self.turn_counts.add_(torch.stack(
          (trial.sum(), lift.sum(), twist.sum(), (trial & turn_ok).sum())
        ))
      passed = passed & (~is_combo | turn_ok)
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
    full_end = lo + self.mix["full"]
    full = (draw >= lo) & (draw < full_end)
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
    if self.recovery:
      # Use part of the remaining adaptive interval. Each eligible side starts
      # at its own frame zero or at an offset into the common 386-frame phase.
      boundary = full_end + self.mix["rise_full"]
      whole = (draw >= full_end) & (draw < boundary)
      lead = (draw >= boundary) & (draw < boundary + self.mix["rise_lead"])
      approach = (
        self.end[pick]
        - self.common_length
        + torch.randint(*LEAD_FRAMES, (len(ids),), device=self.dev)
      )
      self.full_tag[ids] = torch.where(whole, self.rise_slots[pick], self.full_tag[ids])
      self.cmd.time_steps[ids] = torch.where(
        whole, self.first[pick], torch.where(lead, approach, self.cmd.time_steps[ids])
      )
    if self.flips:
      # Reserve the top interval, disjoint from spin, rise and normal full starts.
      combo = draw >= 1.0 - self.mix["combo"]
      practice = draw >= 1.0 - self.mix["combo"] - self.mix["flip"]
      k = torch.searchsorted(self.flip_clip_cdf, torch.rand(len(ids), device=self.dev))
      phase = torch.searchsorted(self.flip_cdf, torch.rand(len(ids), device=self.dev))
      low, high = self.flip_bands[k, phase].unbind(-1)
      combo_band = torch.searchsorted(self.combo_cdf, torch.rand(len(ids), device=self.dev))
      self.combo_starts.scatter_add_(0, combo_band, combo.to(self.combo_starts.dtype))
      combo_low, combo_high = self.combo_bands[combo_band].unbind(-1)
      low = torch.where(combo, combo_low, low)
      high = torch.where(combo, combo_high, high)
      phase = torch.where(combo, combo_band, phase)
      clip = torch.where(combo, self.combo_slot, self.flip_slots[k])
      offset = low + ((high - low) * torch.rand(len(ids), device=self.dev)).long()
      self.cmd.time_steps[ids] = torch.where(
        practice, self.all_starts[clip] + offset, self.cmd.time_steps[ids]
      )
      self.full_tag[ids] = torch.where(
        practice & (phase == 0), clip, self.full_tag[ids]
      )
      entry = self.cmd.time_steps[ids] - self.turn_cost.turn.start
      self.combo_entry[ids] = torch.where((entry >= 0) & (entry < 294), entry, -1)

  def update(self, step, progress):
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
    if self.flips:
      data["F07_practice"] = self.turn_report(progress)
      data["F07_dedicated_resets_by_band"] = self.combo_starts.tolist()
      data["F07_end_without_fall"] = self.combo_finished.item()
      data["F07_metric"] = "full start + finish + single airborne turn 360..380 deg (50 Hz proxy)"
      self.combo_finished.zero_()
      self.combo_starts.zero_()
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

  def __init__(self, *args, recovery=False, flips=False, **kwargs):
    super().__init__(*args, **kwargs)
    self.flips = flips
    self.recovery = recovery or flips

  def count_batches(self, batches, *, policy):
    if policy and self.flips and self.runner.cfg.history_length == 1:
      batches = self.practice.focus_policy(self.runner.replay_buffer, batches)
    return super().count_batches(batches, policy=policy)

  def bind(self, runner):
    super().bind(runner)
    actor_lr = FLIP_ACTOR_LR if self.flips else RECOVERY_ACTOR_LR
    if self.recovery:
      # Restoring the optimizer also restores its LR. Apply an absolute value
      # before CUDA graph capture, preserving Adam moments and Muon momentum.
      for opt in runner.policy_learner.actor_optimizers:
        for group in opt.param_groups:
          if torch.is_tensor(group["lr"]):
            group["lr"].fill_(actor_lr)
          else:
            group["lr"] = actor_lr
    self.practice = RisePractice(
      runner.motion_cmd,
      runner.env.unwrapped.termination_manager,
      self.directory / "rise_practice.json",
      self.resume,
      self.offset,
      recovery=self.recovery,
      flips=self.flips,
      turn_cost=runner.env.unwrapped.reward_manager.get_term_cfg("b93_phase_cost").func
      if self.flips else None,
    )
    if self.recovery:
      print(
        f"[B93] Fine-tuning: flips={self.flips}, actor lr={actor_lr}, "
        f"rise levels={self.practice.level.tolist()}, resets={self.practice.mix}",
        flush=True,
      )

  def after_step(self, step, losses):
    stop = super().after_step(step, losses)
    end = stop or step == self.runner.cfg.max_iterations
    saved = self.updates and (
      end or step == 32 or step % self.runner.cfg.save_interval == 0
    )
    if saved or end or step == 1 or step % 100 == 0:
      progress = step / self.runner.cfg.max_iterations
      if self.duration_s:
        progress = max(progress, (time.monotonic() - self.start) / self.duration_s)
      self.practice.update(step + self.offset, progress)
    if saved:
      write_json(
        self.directory / "rise_checkpoint.json",
        {
          "step": step + self.offset,
          "clips": list(NAMES),
          "schedule": "fine-v1",
          "level": self.practice.level.tolist(),
          "stalls": self.practice.stalls.tolist(),
          "f07_stage_v4": self.practice.stage if self.flips else 0,
        },
      )
    return stop
