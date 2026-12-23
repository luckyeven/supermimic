"""B93 single-environment CPU policy player; never write into a training run."""

import hashlib
import io
import json
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from supermimic.b93_control import check_compiled, controls_for, read_rows  # noqa: E402

torch.set_num_threads(1)
ASSETS = ROOT / "assets/xuandun_b93_v4"
DATASET = "b93_all_v5"


def default_run(root=ROOT):
  """Use the latest saved training run or the bundled checkpoint."""
  logs = root / "logs"
  marker = logs / "B93-checkpoint.txt"
  if marker.is_file():
    name = marker.read_text(encoding="utf-8-sig").strip()
    if name.startswith("b93-") and Path(name).name == name:
      run = logs / name
      if all((run / f).is_file() for f in ("latest.pt", "config.json")):
        return run
  return root / "checkpoints/latest"


def verify_file(path, expected):
  if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise ValueError(f"Checkpoint source mismatch: {path}")


def read_snapshot(path):
  if os.name != "nt":
    return path.read_bytes()
  import ctypes
  import msvcrt
  from ctypes import wintypes as w

  # Let the trainer replace latest.pt even during this read.
  dll = ctypes.WinDLL("kernel32", use_last_error=True)
  open_file = dll.CreateFileW
  open_file.restype = w.HANDLE
  open_file.argtypes = [
    w.LPCWSTR,
    w.DWORD,
    w.DWORD,
    w.LPVOID,
    w.DWORD,
    w.DWORD,
    w.HANDLE,
  ]
  handle = open_file(str(path), 0x80000000, 7, None, 3, 0x80, None)
  if handle == w.HANDLE(-1).value:
    raise ctypes.WinError(ctypes.get_last_error())
  with os.fdopen(
    msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb"
  ) as stream:
    return stream.read()


def network(weights, prefix):
  layers = []
  for i in (0, 3, 6, 9):
    w = weights[prefix + str(i) + ".weight"]
    layers.append(nn.Linear(w.shape[1], w.shape[0]))
    if i != 9:
      layers.extend([nn.LayerNorm(w.shape[0]), nn.GELU()])
  net = nn.Sequential(*layers)
  net.load_state_dict(
    {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
  )
  return net.eval()


def rot(q):
  out = np.empty(9)
  mj.mju_quat2Mat(out, np.asarray(q, dtype=np.float64))
  return out.reshape(3, 3)


class Actor:
  def __init__(self, path, cfg):
    raw = read_snapshot(path)
    self.hash = hashlib.sha256(raw).hexdigest()
    if "checkpoint_sha256" in cfg and self.hash != cfg["checkpoint_sha256"]:
      raise ValueError(f"Checkpoint checksum mismatch: {path}")
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    fp = hashlib.sha256(json.dumps(cfg["source"], sort_keys=True).encode()).hexdigest()
    if ck["task_id"] != cfg["task_id"] or ck["fingerprint"] != fp:
      raise ValueError(f"Incompatible task or control profile in {path}")
    runner = cfg["runner_cfg"]
    if runner["history_length"] != 1 or runner["actor_obs"] != "rep_state":
      raise ValueError("Play requires single-frame rep_state observations")
    self.step = int(ck["step"])
    if "step" in cfg and self.step != cfg["step"]:
      raise ValueError(f"Checkpoint step mismatch: {path}")
    self.w = ck["actor"]
    self.enc = network(self.w, "encoders.motion.")
    self.dec = network(self.w, "decoder.")
    print("Frozen CPU policy", self.step, self.hash, flush=True)

  def norm(self, key, x):
    return (torch.as_tensor(x, dtype=torch.float32) - self.w[key + "._mean"]) / (
      self.w[key + "._std"] + 0.01
    )

  @torch.inference_mode()
  def __call__(self, d, seq, t, prev):
    x, v = d.qpos, d.qvel
    R = rot(x[3:7])
    state = np.concatenate(([x[2]], -R[2], v[:3] @ R, v[3:6], x[7:], v[6:], prev))
    idx = np.minimum(t + 1 + 5 * np.arange(10), len(seq["ref"]) - 1)
    pos = (seq["ref"][idx, :3] - x[:3]) @ R
    ori = (R.T @ seq["R"][idx])[:, :, :2]
    goal = np.concatenate((seq["angles"][idx].ravel(), pos.ravel(), ori.ravel()))
    z = self.enc(self.norm("goal_normalizers.motion", goal)).tanh()
    return self.dec(torch.cat([z, self.norm("obs_normalizer", state)], dim=-1))[
      0
    ].numpy()


class Simulator:
  def __init__(self, directory, *, model_loader=mj.MjModel.from_xml_path):
    self.dir = Path(directory)
    self.cfg = json.loads((self.dir / "config.json").read_text(encoding="utf8"))
    hashes = self.cfg["source"]
    if self.cfg["dataset"] != DATASET:
      raise ValueError(f"Expected {DATASET} motions in {self.dir}")
    motions = ROOT / "data" / DATASET
    for k, f in (
      ("robot", "xuandun_b93.xml"),
      ("joints", "joint_parameters.csv"),
      ("settings", "config/training.json"),
    ):
      verify_file(ASSETS / f, hashes[k])
    control = hashes.get("control")
    rows = controls_for(read_rows(ASSETS), control)
    self.m = m = model_loader(str(ASSETS / "xuandun_b93.xml"))
    self.d = mj.MjData(m)
    self.steps = round(self.cfg["dt"] / m.opt.timestep)
    if (self.steps, m.nu, m.nq, m.nv) != (8, 31, 38, 37) or not np.isclose(
      self.steps * m.opt.timestep, self.cfg["dt"]
    ):
      raise ValueError("Unexpected B93 joint count or timestep")
    m.opt.iterations = self.cfg["solver_iterations"]
    m.opt.ls_iterations = self.cfg["ls_iterations"]
    self.home = np.array([float(r["home_rad"]) for r in rows])
    settings = json.loads((ASSETS / "config/training.json").read_text(encoding="utf8"))
    scales = settings["policy_radians_per_unit"]
    self.scale = np.array([scales[r["name"]] for r in rows])
    if len(rows) != m.nu:
      raise ValueError("Incorrect B93 joint table length")
    for i, r in enumerate(rows):
      if not (
        r["name"] == self.cfg["joints"][i] == m.joint(i + 1).name == m.actuator(i).name
        and m.actuator_trnid[i, 0] == i + 1
      ):
        raise ValueError(f"Actuator mapping mismatch at index {i}")
      # Convert the visualization XML's unit-gear motors to implicit position
      # actuators, matching the B93 mjlab task. Force clamps stay in Nm.
      m.actuator_ctrllimited[i] = False
      m.actuator_forcelimited[i] = True
      m.actuator_forcerange[i] = np.array([-1, 1]) * float(r["effort"])
      m.actuator_gainprm[i, 0] = float(r["stiffness"])
      m.actuator_biastype[i] = mj.mjtBias.mjBIAS_AFFINE
      m.actuator_biasprm[i, :3] = [0, -float(r["stiffness"]), -float(r["damping"])]
    check_compiled(m, control)
    for name in ("L_FOOT_c0", "L_FOOT_c1", "R_FOOT_c0", "R_FOOT_c1"):
      m.geom_priority[m.geom(name).id] = 1
    self.seqs = {}
    for c in self.cfg["clips"]:
      file = motions / c["file"]
      verify_file(file, hashes["clips"][c["id"]])
      with np.load(file, allow_pickle=False) as a:
        if a["joint_names"].tolist() != self.cfg["joints"]:
          raise ValueError(f"Joint order mismatch in {file}")
        if a["joint_pos"].shape != (c["frames"], m.nu) or c["frames"] < 2:
          raise ValueError(f"Unexpected motion length or joint count in {file}")
        R = np.stack([rot(q) for q in a["root_quat_w"]])
        self.seqs[c["id"]] = dict(
          ref=np.column_stack((a["root_pos_w"], a["root_quat_w"], a["joint_pos"])),
          R=R,
          angles=np.column_stack((a["joint_pos"], a["joint_vel"])),
          v0=np.concatenate(
            (a["root_lin_vel_w"][0], R[0].T @ a["root_ang_vel_w"][0], a["joint_vel"][0])
          ),
        )
    if (
      len(self.seqs) != len(self.cfg["clips"])
      or self.seqs.keys() != hashes["clips"].keys()
    ):
      raise ValueError("Inconsistent B93 motion list")
    self.actor = Actor(self.dir / "latest.pt", self.cfg)

  def reset(self, key):
    self.t = 0
    self.seq = self.seqs[key]
    mj.mj_resetData(self.m, self.d)
    self.d.qpos[:] = self.seq["ref"][0]
    self.d.qvel[:] = self.seq["v0"]
    self.d.ctrl[:] = self.d.qpos[7:]
    self.prev = np.zeros(31)
    mj.mj_forward(self.m, self.d)

  def action(self):
    return self.actor(self.d, self.seq, self.t, self.prev)

  def tick(self, on_substep=None):
    act = self.action()
    if not np.isfinite(act).all():
      raise ValueError("Nonfinite controls")
    self.d.ctrl[:] = self.home + self.scale * act
    if on_substep is None:
      mj.mj_step(self.m, self.d, nstep=self.steps)
    else:
      # mj_step leaves the collision and kinematic caches at the start
      # of the integration interval. Observe those together, never combine
      # the old contacts with the newly integrated qpos.
      for _ in range(self.steps):
        mj.mj_step(self.m, self.d)
        on_substep(self.d)
    self.prev = act
    self.t += 1
    if abs(self.d.time - self.t * self.cfg["dt"]) > 1.0e-6:
      raise ValueError("Simulation reset")
    return self.d.qpos.copy()
