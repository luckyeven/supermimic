"""Train or resume the B93 tracker on the full, ordered V5 motion library."""

from __future__ import annotations

import argparse
import hashlib
import json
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
from supermimic.runners.b93_focus import FOCUS, B93BalancedCost
from supermimic.runners.local_session import write_json
from supermimic.runners.rise_practice import (
  BALANCED_BANDS,
  BALANCED_MIX,
  BALANCED_PHASES,
  BALANCED_SPIN_CDF,
  FINE_STAGES,
  BalancedSession,
)
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.xuandun import ASSETS, TASK_ID, xuandun_env_cfg

ROOT = Path(__file__).resolve().parents[3]

DATASET = "b93_all_v5"
MOTIONS = ROOT / "data" / DATASET


def digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(source: dict) -> str:
  return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def read_motions() -> dict:
  """Check all files before allocating GPU memory or opening a run."""
  manifest = json.loads((MOTIONS / "manifest.json").read_text(encoding="utf8"))
  clips = manifest["clips"]
  ids = {clip["id"] for clip in clips}
  if len(clips) != 64 or len(ids) != 64 or not set(FOCUS) <= ids:
    raise ValueError("Expected 64 distinct V5 motions including recovery and spin")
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


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--directory", type=Path, required=True)
  parser.add_argument("--resume", type=Path, help="Checkpoint with optimizer states")
  parser.add_argument("--iterations", type=int, default=100_000)
  parser.add_argument("--envs", type=int, default=1096)
  parser.add_argument(
    "--gui", action="store_true", help="Publish live poses for the Windows viewer"
  )
  parser.add_argument("--seed", type=int, default=93)
  args = parser.parse_args()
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
  if args.resume:
    previous = json.loads(
      (args.resume.parent / "config.json").read_text(encoding="utf8")
    )
    if (
      previous["source"] != source
      or previous["clips"] != clips
      or previous["joints"] != manifest["joint_names"]
    ):
      parser.error("Robot, motion order or PD profile differs from the checkpoint")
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
  cfg.rewards["b93_phase_cost"] = RewardTermCfg(func=B93BalancedCost, weight=-1.0)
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
  params.policy.horizon = 16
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
    local=BalancedSession(directory, fingerprint(source), args.resume, gui=args.gui)
  )


if __name__ == "__main__":
  main()
