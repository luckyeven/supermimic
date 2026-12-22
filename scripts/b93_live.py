"""Native MuJoCo window for the local Windows/WSL training pair.

No policy inference or stepping. One atomic snapshot contains all the live worlds.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MJCF = ROOT / "assets/xuandun_b93_v4/xuandun_b93.xml"


class Preview:
  def __init__(self, directory: Path):
    self.directory = directory
    self.frame = Path(r"\\wsl.localhost\Ubuntu\dev\shm") / (directory.name + ".npz")
    self.cfg = json.loads((directory / "config.json").read_text(encoding="utf8"))
    model = MJCF
    if (
      not self.cfg["gui"]
      or hashlib.sha256(model.read_bytes()).hexdigest() != self.cfg["source"]["robot"]
    ):
      raise ValueError("Robot or session does not match live training")
    self.n = self.cfg["num_envs"]
    self.ends = np.cumsum([c["frames"] for c in self.cfg["clips"]])
    self.names = [c["id"] for c in self.cfg["clips"]]
    self.m = mj.MjModel.from_xml_path(str(model))
    if [self.m.joint(i).name for i in range(1, self.m.njnt)] != self.cfg["joints"]:
      raise ValueError("Unexpected joint order")
    self.m.vis.global_.fovy = 37
    self.m.vis.quality.offsamples = 1
    self.m.vis.map.zfar = 48
    self.m.vis.map.fogstart = 20
    self.m.vis.map.fogend = 45
    self.m.vis.headlight.ambient[:] = [0.63, 0.65, 0.69]
    self.m.light_type[:] = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    self.m.light_diffuse[:] = [[0.5, 0.5, 0.53], [0.27, 0.28, 0.32]]
    self.m.light_specular[:] = [[0.25, 0.25, 0.28], [0.10, 0.11, 0.13]]
    self.m.geom("floor").rgba[:] = [0.36, 0.40, 0.44, 1.0]
    self.d = mj.MjData(self.m)
    self.opt = mj.MjvOption()
    self.opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    self.opt.sitegroup[:] = 0
    self.cam = mj.MjvCamera()
    self.pert = mj.MjvPerturb()
    self.scene = mj.MjvScene(self.m, maxgeom=2400)
    self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
    self.start = 0
    self.width = 3
    self.field = None
    self.all_worlds = True
    self.displayed = 0
    self.step = -1
    self.stamp = 0.0
    self.paused = False
    self.changed = True
    self.snapshot = True
    self.status = ""
    self.xy = (0.0, 0.0)
    self.center()

  def center(self):
    self.cam.azimuth = 161
    self.cam.elevation = -33 if self.width > 1 else -11
    self.cam.distance = {1: 4.0, 2: 8.4, 3: 12.4, 4: 16.4}[self.width]
    self.cam.lookat[:] = [0.0, 0.0, 0.30 if self.width > 1 else 0.8]
    self.changed = True

  def key(self, w, key, scancode, action, mods):
    if action not in (glfw.PRESS, glfw.REPEAT):
      return
    if key == glfw.KEY_ESCAPE:
      glfw.set_window_should_close(w, True)
    elif key in (glfw.KEY_0, glfw.KEY_A):
      self.all_worlds = True
      self.field.reset()
    elif glfw.KEY_1 <= key <= glfw.KEY_4:
      self.all_worlds = False
      self.width = key - glfw.KEY_0
      self.center()
    elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT) and not self.all_worlds:
      self.start = (
        self.start + (1 if key == glfw.KEY_RIGHT else -1) * self.width**2
      ) % self.n
    elif key == glfw.KEY_HOME:
      self.start = 0
      self.field.reset()
      self.center()
    elif key == glfw.KEY_SPACE and action == glfw.PRESS:
      self.paused = not self.paused
    elif key == glfw.KEY_S and action == glfw.PRESS:
      self.snapshot = True
    self.changed = True

  def mouse(self, w, x, y):
    oldx, oldy = self.xy
    self.xy = (x, y)
    h = max(1, glfw.get_window_size(w)[1])
    if self.all_worlds:
      f = self.field
      if glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_RIGHT):
        f.pan += np.array(
          [2 * (x - oldx) / max(1, glfw.get_window_size(w)[0]), -2 * (y - oldy) / h]
        )
      elif glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT):
        f.yaw += (x - oldx) * 0.30
        f.pitch = np.clip(f.pitch + (y - oldy) * 0.24, 10.0, 89.0)
      else:
        return
      self.changed = True
      return
    if glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT):
      mode = mj.mjtMouse.mjMOUSE_ROTATE_H
    elif glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_RIGHT):
      mode = mj.mjtMouse.mjMOUSE_MOVE_V
    else:
      return
    mj.mjv_moveCamera(
      self.m, mode, (x - oldx) / h, (y - oldy) / h, self.scene, self.cam
    )
    self.changed = True

  def click(self, w, button, action, mods):
    if not self.all_worlds or button != glfw.MOUSE_BUTTON_LEFT:
      return
    xy = np.array(glfw.get_cursor_pos(w))
    if action == glfw.PRESS:
      self.pressed = xy
    elif (
      hasattr(self, "pressed")
      and np.linalg.norm(xy - self.pressed) < 4
      and hasattr(self.field, "view")
    ):
      i = self.field.pick(*(xy / np.maximum(1, glfw.get_window_size(w))))
      if i is not None:
        self.start = i
        self.all_worlds = False
        self.width = 1
        self.center()

  def scroll(self, w, x, y):
    if self.all_worlds:
      f = self.field
      new_zoom = np.clip(f.zoom * 1.22**y, 1.0, 10.0)
      cursor = np.array(glfw.get_cursor_pos(w)) / np.maximum(1, glfw.get_window_size(w))
      pivot = (cursor - 0.5) * [2.0, -2.0]
      f.pan = (
        pivot + (f.pan - pivot) * (new_zoom / f.zoom) if new_zoom > 1 else np.zeros(2)
      )
      f.zoom = new_zoom
      self.changed = True
      return
    self.cam.distance = np.clip(self.cam.distance * 0.9**y, 0.4, 33)
    self.changed = True

  def read(self):
    try:
      with np.load(io.BytesIO(self.frame.read_bytes()), allow_pickle=False) as f:
        step = int(f["step"])
        if step == self.step:
          return
        q = f["worlds"]
        if q.shape != (self.n, self.m.nq + 1) or not np.isfinite(q).all():
          raise ValueError("Invalid live state")
        self.frame_data = q
        self.stamp = float(f["timestamp"])
        self.updates = int(f["updates"])
        self.step = step
        self.changed = True
    except (OSError, EOFError, zipfile.BadZipFile):
      return

  def draw(self, w, ctx):
    width, height = glfw.get_framebuffer_size(w)
    if not width or not height or self.step < 0:
      return
    view = mj.MjrRect(0, 0, width, height)
    if self.all_worlds:
      self.field.draw(width, height, self.frame_data, self.step)
      self.displayed = self.n
      text = f"All {self.n:,} environments"
    else:
      text = self.draw_detail(view)
      self.displayed = min(self.n, self.width**2)
    target = self.cfg["runner_cfg"]["max_iterations"] + self.offset
    self.overlay(w, ctx, view, width, height, text, target)

  def draw_detail(self, view):
    ctx = self.context
    size = self.width
    count = min(self.n, size**2)
    for j in range(count):
      i = (self.start + j) % self.n
      self.d.qpos[:] = self.frame_data[i, :-1]
      # Follow XY in each displayed world. Heights, orientations and all
      # 31 joint positions are the raw simulator state, never reference poses.
      if size > 1:
        self.d.qpos[0] = ((size - 1) / 2 - j // size) * 2.42
        self.d.qpos[1] = (j % size - (size - 1) / 2) * 2.74
      else:
        # In the single-world view the camera follows the original XY.
        self.cam.lookat[:2] = self.d.qpos[:2]
      mj.mj_forward(self.m, self.d)
      if j == 0:
        mj.mjv_updateScene(
          self.m,
          self.d,
          self.opt,
          self.pert,
          self.cam,
          mj.mjtCatBit.mjCAT_ALL,
          self.scene,
        )
      else:
        mj.mjv_addGeoms(
          self.m, self.d, self.opt, self.pert, mj.mjtCatBit.mjCAT_DYNAMIC, self.scene
        )
    # Floor markers are render-only, never inserted in the training simulation.
    for axis, spacing in enumerate((2.42, 2.74)):
      for n in range(-10, 11):
        pos = np.array([0.0, 0.0, 0.0004])
        dims = np.array([25.0, 25.0, 0.0003])
        pos[axis] = (n + (size % 2) * 0.5) * spacing
        dims[axis] = 0.006
        mj.mjv_initGeom(
          self.scene.geoms[self.scene.ngeom],
          mj.mjtGeom.mjGEOM_BOX,
          dims,
          pos,
          np.eye(3).ravel(),
          np.array([0.25, 0.29, 0.33, 1], np.float32),
        )
        self.scene.ngeom += 1
    mj.mjr_render(view, self.scene, ctx)
    clip = self.names[
      np.searchsorted(self.ends, self.frame_data[self.start, -1], side="right")
    ]
    end = (self.start + count - 1) % self.n
    text = (
      f"Env {self.start + 1}   {clip}"
      if count == 1
      else f"Envs {self.start + 1} - {end + 1}   /   {self.n:,}"
    )
    return text

  def overlay(self, w, ctx, view, width, height, text, target):
    if self.all_worlds:
      top = mj.MjrRect(0, height - 40, width, 40)
      bottom = mj.MjrRect(0, 0, width, 34)
      mj.mjr_rectangle(top, 0.055, 0.085, 0.12, 1.0)
      mj.mjr_rectangle(bottom, 0.055, 0.085, 0.12, 1.0)
      mj.mjr_overlay(
        mj.mjtFont.mjFONT_NORMAL,
        mj.mjtGridPos.mjGRID_LEFT,
        top,
        f"XUANDUN   /   B93      {self.status}       {text}",
        "",
        ctx,
      )
      mj.mjr_overlay(
        mj.mjtFont.mjFONT_NORMAL,
        mj.mjtGridPos.mjGRID_RIGHT,
        top,
        f"Step  {self.step:,} / {target:,}      Updates  {self.updates:,}",
        "",
        ctx,
      )
      mj.mjr_overlay(
        mj.mjtFont.mjFONT_NORMAL,
        mj.mjtGridPos.mjGRID_LEFT,
        bottom,
        "Click  Inspect      Wheel  Zoom      Drag  Orbit      Right drag  Pan      0  Overview      1-4  Detail      Space  Freeze      S  Capture",
        "",
        ctx,
      )
    else:
      self.detail_labels(ctx, view, text, target)
    if self.snapshot:
      frame = np.empty((height, width, 3), np.uint8)
      mj.mjr_readPixels(frame, None, view, ctx)
      Image.fromarray(frame[::-1]).save(
        self.directory / ("overview.png" if self.all_worlds else "preview.png")
      )
      self.snapshot = False
    glfw.swap_buffers(w)
    self.changed = False

  def detail_labels(self, ctx, view, text, target):
    mj.mjr_overlay(
      mj.mjtFont.mjFONT_SHADOW,
      mj.mjtGridPos.mjGRID_TOPLEFT,
      view,
      f"XUANDUN   B93    |    {self.status}\n{text}",
      "",
      ctx,
    )
    mj.mjr_overlay(
      mj.mjtFont.mjFONT_SHADOW,
      mj.mjtGridPos.mjGRID_TOPRIGHT,
      view,
      f"Step {self.step:,} / {target:,}\nUpdates {self.updates:,}",
      "",
      ctx,
    )
    mj.mjr_overlay(
      mj.mjtFont.mjFONT_SHADOW,
      mj.mjtGridPos.mjGRID_BOTTOMLEFT,
      view,
      "0  All    1-4  Grid     Left / Right  Page     Drag  Orbit     Wheel  Zoom     Space  Freeze view     S  Capture",
      "",
      ctx,
    )

  def run(self):
    if not glfw.init():
      raise RuntimeError("GLFW initialization failed")
    try:
      glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
      glfw.window_hint(glfw.SAMPLES, 2)
      mode = glfw.get_video_mode(glfw.get_primary_monitor())
      width = min(int(mode.size.width * 0.965), 2400)
      height = min(int(mode.size.height * 0.88), 1440)
      w = glfw.create_window(width, height, "玄盾 B93  |  SuperMimic", None, None)
      if not w:
        raise RuntimeError("OpenGL window unavailable")
      glfw.set_window_pos(
        w, (mode.size.width - width) // 2, (mode.size.height - height) // 2
      )
      glfw.make_context_current(w)
      glfw.swap_interval(1)
      ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_150)
      from b93_overview import Field

      self.field = Field(self.m, self.n)
      self.context = ctx
      print(
        f"Instanced rendering: {self.n} worlds, {len(self.field.mesh) // 3} triangles per model",
        flush=True,
      )
      glfw.set_mouse_button_callback(w, self.click)
      glfw.set_key_callback(w, self.key)
      glfw.set_cursor_pos_callback(w, self.mouse)
      glfw.set_scroll_callback(w, self.scroll)
      glfw.set_framebuffer_size_callback(w, lambda *_: setattr(self, "changed", True))
      self.offset = 0
      start_file = self.directory / "start.json"
      try:
        shown = False
        prev_check = 0
        prev_log = 0
        while not glfw.window_should_close(w):
          now = time.monotonic()
          if start_file and start_file.is_file():
            self.offset = json.loads(start_file.read_text())["step"]
            start_file = None
          if now - prev_check > 0.05 and not self.paused:
            self.read()
            prev_check = now
          state = (
            "ENDED"
            if (self.directory / "exit-code.txt").exists()
            else "VIEW PAUSED"
            if self.paused
            else "WAITING"
            if time.time() - self.stamp > 8
            else "LIVE"
          )
          if state != self.status:
            self.status = state
            self.changed = True
          if (
            self.changed
            and self.step >= 0
            and not glfw.get_window_attrib(w, glfw.ICONIFIED)
          ):
            self.draw(w, ctx)
            if not shown:
              glfw.show_window(w)
              shown = True
            if now - prev_log > 3:
              glfw.set_window_title(
                w,
                f"玄盾 B93   |   SuperMimic   ·   {self.n:,} 环境   ·   {self.status}   ·   {self.step:,}",
              )
              print(
                f"{state} step={self.step} updates={self.updates} worlds={self.n} displayed={self.displayed} mode={'all' if self.all_worlds else 'detail'}",
                flush=True,
              )
              prev_log = now
          if not shown and state == "ENDED":
            raise RuntimeError("Training exited before publishing a live frame.")
          glfw.wait_events_timeout(0.022 if shown else 0.1)
      finally:
        self.field.close()
        ctx.free()
    finally:
      glfw.terminate()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("directory", type=Path)
  args = parser.parse_args()
  for _ in range(1200):
    if (args.directory / "config.json").is_file():
      break
    if (args.directory / "exit-code.txt").exists():
      raise RuntimeError("Training exited before the environment was ready")
    time.sleep(0.1)
  Preview(args.directory).run()
