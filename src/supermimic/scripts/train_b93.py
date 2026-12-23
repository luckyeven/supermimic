"""Train or resume the B93 tracker on the full, ordered V5 motion library."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.managers import RewardTermCfg

from supermimic.b93_control import (
  check_compiled,
  export_controls,
  peak_profile,
  read_rows,
)
from supermimic.runners.b93_focus import (
  COMBO_FLIGHTS,
  FLIP_TIMING,
  FOCUS,
  B93BalancedCost,
  FlipCost,
  RecoveryCost,
)
from supermimic.runners.local_session import write_json
from supermimic.runners.rise_practice import (
  BALANCED_BANDS,
  BALANCED_MIX,
  BALANCED_PHASES,
  BALANCED_SPIN_CDF,
  COMBO_BANDS,
  COMBO_CDF,
  FINE_STAGES,
  FLIP_ACTOR_LR,
  FLIP_BANDS,
  FLIP_CDF,
  FLIP_MIX,
  LEAD_FRAMES,
  RECOVERY_ACTOR_LR,
  RECOVERY_MIX,
  TURN_STAGES,
  BalancedSession,
)
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.xuandun import ASSETS, TASK_ID, xuandun_env_cfg

ROOT = Path(__file__).resolve().parents[3]

DATASET = "b93_all_v5"
MOTIONS = ROOT / "data" / DATASET
FLIPS = tuple(FLIP_TIMING)


def digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(source: dict) -> str:
  return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def read_motions() -> dict:
  """Check all files before allocating GPU memory or opening a run."""
  manifest = json.loads((MOTIONS / "manifest.json").read_text(encoding="utf8"))
  clips = manifest["clips"]
  ids = {clip["id"] for clip in clips}
  if (
    len(clips) != len(ids)
    or not set(FOCUS) <= ids
    or tuple(c["id"] for c in clips if c["group"] == "flip") != FLIPS
  ):
    raise ValueError("Expected unique motion IDs including recovery, spin and F01-F07")
  for clip in clips:
    name = clip["file"]
    if (
      name != clip["id"] + ".npz"
      or Path(name).name != name
      or digest(MOTIONS / name) != clip["sha256"]
    ):
      raise ValueError(f"Invalid motion file or changed content: {name}")
  for name in ("xuandun_b93.xml", "config/joints.json", "joint_parameters.csv"):
    if (
      digest(ASSETS / name) != manifest["source_sha256"][f"assets/{ASSETS.name}/{name}"]
    ):
      raise ValueError(f"Motion library does not match the robot: {name}")
  return manifest


def check_resume(previous: dict, source: dict, manifest: dict) -> str:
  """Only extend an existing library. Never reinterpret a saved motion index."""
  original = previous["clips"]
  prefix = manifest["clips"][:len(original)]
  expected = dict(source, clips={c["id"]: c["sha256"] for c in prefix})
  if (
    not original
    or previous["dataset"] != DATASET
    or original != prefix
    or previous["source"] != expected
    or previous["joints"] != manifest["joint_names"]
  ):
    raise ValueError("Robot, control, or existing reference data differs from checkpoint")
  return fingerprint(expected)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--directory", type=Path, required=True)
  parser.add_argument("--resume", type=Path, help="Checkpoint with optimizer states")
  parser.add_argument("--iterations", type=int, default=100_000)
  parser.add_argument("--hours", type=float, help="Stop after this many training hours")
  parser.add_argument("--flips", action="store_true", help="Emphasize F07 and F01-F06 within the full library")
  parser.add_argument("--envs", type=int, default=1096)
  parser.add_argument(
    "--gui", action="store_true", help="Publish live poses for the Windows viewer"
  )
  parser.add_argument("--seed", type=int, default=93)
  parser.add_argument(
    "--recovery",
    action="store_true",
    help="Fine-tune full get-ups within the full motion curriculum",
  )
  args = parser.parse_args()
  if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
    parser.error("--hours must be positive and finite")
  duration_s = args.hours * 3600 if args.hours is not None else None
  args.recovery = args.recovery or args.flips
  if args.envs < 1 or args.iterations < 1:
    parser.error("iterations and envs must be positive")
  directory = args.directory.resolve()
  directory.mkdir(exist_ok=True, parents=True)
  if any((directory / f).exists() for f in ("config.json", "latest.pt", "STOP")):
    raise FileExistsError("Choose a new log directory to preserve the previous run.")
  manifest = read_motions()
  clips = manifest["clips"]
  rows = read_rows(ASSETS)
  control = peak_profile(rows, match_hip=True)
  source = {
    "robot": digest(ASSETS / "xuandun_b93.xml"),
    "joints": digest(ASSETS / "joint_parameters.csv"),
    "settings": digest(ASSETS / "config/training.json"),
    "clips": {c["id"]: c["sha256"] for c in clips},
    "control": control,
  }
  resume_key = None
  if args.resume:
    previous = json.loads(
      (args.resume.parent / "config.json").read_text(encoding="utf8")
    )
    args.recovery = args.recovery or previous.get("recovery", False)
    resume_key = check_resume(previous, source, manifest)
    extra = clips[len(previous["clips"]):]
    if extra:
      print("[B93] Appending motions:", ", ".join(c["id"] for c in extra), flush=True)
    if (
      "checkpoint_sha256" in previous
      and digest(args.resume) != previous["checkpoint_sha256"]
    ):
      parser.error("Bundled checkpoint checksum mismatch")

  if not torch.cuda.is_available():
    raise RuntimeError("No CUDA device available in the training environment")
  device = setup_device("cuda:0")
  torch.manual_seed(args.seed)
  cfg = xuandun_env_cfg(assets=ASSETS, control=control)
  cfg.seed = args.seed
  cost = FlipCost if args.flips else RecoveryCost if args.recovery else B93BalancedCost
  cfg.rewards["b93_phase_cost"] = RewardTermCfg(func=cost, weight=-1.0)
  focus_cfg = dict(
    version="balanced-library-v1",
    reset_mix=BALANCED_MIX,
    rise_stages=FINE_STAGES,
    spin_bands=BALANCED_BANDS,
    spin_phases=BALANCED_PHASES,
    spin_cdf=BALANCED_SPIN_CDF,
    full_start_weight="(1 + 2 * decayed_misses / (8 + decayed_trials)) / frames",
    report_decay=0.95,
  )
  if args.recovery:
    focus_cfg.update(
      version="recovery-v1",
      reset_mix=RECOVERY_MIX,
      actor_lr=RECOVERY_ACTOR_LR,
      lead_frames_half_open=LEAD_FRAMES,
    )
  if args.flips:
    for c in clips:
      key = c["id"]
      if key in ("F03", "F04") and tuple(c["flight_frames"]) != FLIP_TIMING[key][1:]:
        parser.error(f"{key} flight frames differ from the practice schedule")
      if key == "F07" and (
        tuple(map(tuple, c["flight_ranges"])) != COMBO_FLIGHTS
        or c["punch_frame"] != 69 or c["frames"] != FLIP_TIMING[key][0]
      ):
        parser.error("F07 contact frames differ from the practice schedule")
    focus_cfg.update(
      version="flip-launch-v4", reset_mix=FLIP_MIX, actor_lr=FLIP_ACTOR_LR,
      turn_stages=TURN_STAGES, turn_stance_frames=[175, 185],
      turn_angular_momentum_target="nominal MJCF centroidal Lz from F07 188:211",
      f07_turn=dict(target_deg=368, target_frame=214, min_air_deg=360,
                    max_air_deg=380, training_hz=50, play_hz=400),
      flip_bands=FLIP_BANDS, flip_phase_cdf=FLIP_CDF, flip_timing=FLIP_TIMING,
      combo_bands=COMBO_BANDS, combo_phase_cdf=COMBO_CDF, combo_flights=COMBO_FLIGHTS,
    )
  motion = cfg.commands["motion"]
  motion.sampling_mode = "external"
  dt = cfg.sim.mujoco.timestep * cfg.decimation
  if abs(dt * manifest["fps"] - 1) > 1e-7:
    raise ValueError("Motion frame rate and physics step disagree")
  if args.resume and previous["dt"] != dt:
    parser.error("Simulation step differs from the checkpoint")
  export_controls(directory, rows, control)
  paths = [MOTIONS / c["file"] for c in clips]
  motion.motion_file = [str(p) for p in paths]
  cfg.episode_length_s = max(
    cfg.episode_length_s, (max(c["frames"] for c in clips) + 2) * dt
  )
  params = SuperMimicRunnerCfg(
    run_name=directory.name,
    actor_obs="rep_state",
    sampling_mode="return",
    buffer_size=512,
    dynamics_hidden_dims=(512, 512, 256),
    actor_hidden_dims=(512, 256, 128),
    critic_hidden_dims=(256, 128),
    max_iterations=args.iterations,
    replay_ratio=8,
    log_interval=100,
    save_interval=1000,
  )
  # Scale the replay minibatches, not the amount of replay per transition.
  # This limits optimizer launches on the laptop when using 1096 worlds.
  batch_size = 1024 if args.envs >= 1024 else 256
  params.wm.batch_size = batch_size
  params.wm.num_batches = 2
  params.wm.horizon = 8
  params.policy.batch_size = batch_size
  # Include the entire final flight (28 steps) in one differentiable rollout.
  params.policy.horizon = 32 if args.flips else 16
  if args.flips and batch_size == 1024:
    params.policy.batch_size = 768
  run = {
    "pid": os.getpid(),
    "task_id": TASK_ID,
    "seed": args.seed,
    "gpu": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "num_envs": args.envs,
    "gui": args.gui,
    "dt": dt,
    "episode_length_s": cfg.episode_length_s,
    "ls_iterations": cfg.sim.mujoco.ls_iterations,
    "solver_iterations": cfg.sim.mujoco.iterations,
    "runner_cfg": asdict(params),
    "source": source,
    "dataset": DATASET,
    "asset_dir": ASSETS.name,
    "simulation_only": True,
    "rise_practice": True,
    "balance": True,
    "recovery": args.recovery,
    "flips": args.flips,
    "duration_s": duration_s,
    "focus": focus_cfg,
    "clips": clips,
    "joints": manifest["joint_names"],
    "resume": str(args.resume) if args.resume else None,
  }
  write_json(directory / "config.json", run)
  print(
    f"[B93] {run['gpu']} | {args.envs} environments | {dt:g} s | {len(paths)} clips"
  )
  env = create_env(cfg, args.envs, device)
  robot = env.unwrapped.scene["robot"]
  if env.num_envs != args.envs or tuple(env.unwrapped.sim.data.qpos.shape) != (
    args.envs,
    38,
  ):
    raise ValueError("Unexpected number of simulators or generalized positions")
  if list(robot.joint_names) != run["joints"] or env.num_actions != 31:
    raise ValueError("B93 joint/action order mismatch")
  check_compiled(env.unwrapped.sim.mj_model, control)
  print(f"[B93] Verified all 31 torque limits and PD gains: {control['version']}")
  runner = SuperMimicRunner(env=env, cfg=params, task_id=TASK_ID, device=device)
  if runner.motion.motion_names != [c["id"] for c in clips]:
    raise ValueError("Reference order changed during loading")
  if runner.motion.time_step_total != sum(c["frames"] for c in clips):
    raise ValueError("Reference frame count mismatch")
  print(f"[B93] References {runner.motion.time_step_total} frames", flush=True)
  runner.run(
    local=BalancedSession(
      directory, fingerprint(source), args.resume, resume_fingerprint=resume_key,
      gui=args.gui, recovery=args.recovery, flips=args.flips, duration_s=duration_s,
    )
  )


if __name__ == "__main__":
  main()
