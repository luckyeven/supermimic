"""Local, read-only B93 log bridge. Run with a separate TensorBoard Python."""

import argparse
import json
import math
import re
import time
from pathlib import Path

from tensorboard import program
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def lines(path, offsets):
  """Consume only complete lines, with no open handles between polls."""
  if not path.is_file():
    return
  with path.open("rb") as f:
    f.seek(offsets.get(path, 0))
    for raw in f:
      if not raw.endswith(b"\n"):
        break
      offsets[path] = f.tell()
      yield raw.decode("utf8", errors="replace").strip()


def practice(row):
  scores = {}
  for i, name in enumerate(row["clips"]):
    scores[f"02 起身课程等级/{name}"] = row["level"][i]
    scores[f"03 起身下轮起始帧/{name}"] = row["next_start_frames"][i]
    # The rise counts overlap until reset. Publish each completed window once.
    n = row["episodes"][i]
    if n >= 64:
      scores[f"04 起身当前分段完成率/{name}"] = 100 * row["end_without_fall"][i] / n
  for i, phase in enumerate(row.get("spin_phases", [])):
    n = row["spin_episodes"][i]
    if n:
      tag = "01 回旋踢从头完成率" if phase == "full" else "05 回旋踢分段完成率"
      scores[f"{tag}/{phase}"] = 100 * row["spin_end_without_fall"][i] / n
  whole = row.get("full_library", {})
  n = sum(v[0] for v in whole.values())
  if n:
    scores["06 整段训练/本窗口结束次数"] = n
    scores["06 整段训练/本窗口完成率"] = 100 * sum(v[1] for v in whole.values()) / n
    scores["06 整段训练/本窗口覆盖动作数"] = sum(v[0] > 0 for v in whole.values())
  return scores


def emit(writer, step, stamp, scores):
  values = [
    Summary.Value(tag=name, simple_value=v)
    for name, v in scores.items()
    if math.isfinite(v)
  ]
  if values:
    writer.add_event(Event(wall_time=stamp, step=step, summary=Summary(value=values)))


class Monitor:
  def __init__(self, run):
    self.run = run
    self.offsets = {}
    self.times = {}
    self.iteration = None
    self.episode = {}
    cfg = json.loads((run / "config.json").read_text(encoding="utf8"))
    self.interval = cfg["runner_cfg"]["log_interval"]
    self.steps = cfg["runner_cfg"]["max_iterations"]
    self.start = None

  def update(self, writer):
    for line in lines(self.run / "history.jsonl", self.offsets):
      row = json.loads(line)
      step = row["step"]
      self.start = row["target"] - self.steps
      self.times[step] = row["timestamp"]
      scores = {
        "00 训练/总步数": step,
        "00 训练/本轮进度百分比": 100 * (step - self.start) / self.steps,
        "00 训练/显存峰值 MiB": row["peak_gpu_mib"],
        **row["losses"],
      }
      if row["samples_this_run"]:
        for name, count in row["per_clip"].items():
          scores[f"采样占比百分比/{name}"] = 100 * count / row["samples_this_run"]
      emit(writer, step, row["timestamp"], scores)
    if self.start is None:
      return
    for line in lines(self.run / "rise_practice.jsonl", self.offsets):
      row = json.loads(line)
      step = row["step"]
      emit(writer, step, self.times.get(step, time.time()), practice(row))
    # A console iteration corresponds to a block of log_interval simulation steps.
    for line in lines(self.run / "train.log", self.offsets):
      m = re.search(r"Learning iteration (\d+)/", line)
      if m:
        self.iteration = int(m[1])
        self.episode = {}
      if self.iteration is None:
        continue
      if line.startswith("Iteration time:"):
        if self.iteration:
          # Logger uses zero-based loop indices, local_session counts completed steps.
          step = self.start + self.interval * self.iteration + 1
          emit(writer, step, self.times.get(step - 1, time.time()), self.episode)
        self.iteration = None
        continue
      name, _, value = line.partition(":")
      if name in ("Mean reward", "Mean episode length", "Steps per second"):
        name = "00 训练/" + name
      elif not name.startswith(
        ("Metrics/motion/", "Episode_Reward/", "Episode_Termination/")
      ):
        continue
      self.episode[name] = float(value)
    writer.flush()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--port", type=int, default=6006)
  parser.add_argument("--run", type=Path)
  args = parser.parse_args()
  logs = Path(__file__).resolve().parents[1] / "logs"
  run = args.run or logs / (logs / "B93-current.txt").read_text().strip()
  monitor = Monitor(run)
  logdir = run.resolve() / "tensorboard" / str(time.time_ns())
  writer = EventFileWriter(str(logdir / run.name))
  try:
    monitor.update(writer)
    tb = program.TensorBoard()
    tb.configure(
      argv=[
        "tensorboard",
        "--logdir",
        str(logdir),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--reload_interval",
        "5",
        "--load_fast",
        "false",
      ]
    )
    print(tb.launch(), flush=True)
    while True:
      time.sleep(5)
      try:
        monitor.update(writer)
      except PermissionError:
        continue  # A writer can briefly hold an exclusive file lock on Windows.
  finally:
    writer.close()


if __name__ == "__main__":
  main()
