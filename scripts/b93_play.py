"""Run a B93 checkpoint locally with live MuJoCo simulation and CPU inference."""

import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path

# Keep the GPU available for a concurrent training run.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import glfw
import mujoco as mj
import numpy as np
from b93_play_policy import ROOT, Actor, Simulator, default_run
from b93_turn import TurnJudge
from PIL import Image, ImageDraw, ImageFont

GROUPS = {
  "walk": "行走",
  "fight": "格斗",
  "rise": "起身",
  "run": "跑步",
  "patrol": "执勤",
  "dive": "扑倒",
  "dance": "舞蹈",
  "locomotion": "全向行走",
  "traffic": "交通示意",
  "reception": "接待",
  "coordination": "协作",
  "work": "作业",
  "flip": "翻腾",
}
GROUP_KEYS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "F1", "F2", "F3")
GROUP_SHORTCUTS = dict(
  zip((getattr(glfw, "KEY_" + k) for k in GROUP_KEYS), GROUPS, strict=True)
)


def group_legend(active):
  return "   ".join(
    f"{key} {GROUPS[group]}"
    for key, group in zip(GROUP_KEYS, GROUPS, strict=True)
    if group in active
  )


SPEEDS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
INK, TEXT, MUTED, BLUE, AMBER = "#101D2D", "#F5F9FF", "#AABDD0", "#60DCED", "#FFB464"


@lru_cache(maxsize=32)
def font(size, bold=False):
  name = "msyhbd.ttc" if bold else "msyh.ttc"
  path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
  return ImageFont.truetype(str(path), size)


TURN_FAILURES = {
  "short_turn": "空中未转满一周",
  "missing_flight": "未检测到有效腾空",
  "wrong_sequence": "前翻衔接异常",
  "pre_rotation": "地面提前转体",
  "inverted": "腾空倾角过大",
  "reversal": "转体方向反复",
  "overspin": "转体过量",
  "nonfoot_contact": "非足部触地",
  "landing_heading": "落地方向偏差",
  "unstable_finish": "落地未站稳",
}


def viewer_model(path):
  """Use the simulator's model for display with a sky gradient."""
  spec = mj.MjSpec.from_file(path)
  spec.add_texture(
    type=mj.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
    width=128,
    height=768,
    rgb1=[0.43, 0.53, 0.63],
    rgb2=[0.81, 0.85, 0.90],
  )
  return spec.compile()


class Play:
  def __init__(self, folder=None):
    self.folder = folder
    self.sim = Simulator(folder or default_run(), model_loader=viewer_model)
    self.fps = 1 / self.sim.cfg["dt"]
    self.clips = sorted(self.sim.cfg["clips"], key=lambda c: list(GROUPS).index(c["group"]))
    self.groups = {}
    for i, c in enumerate(self.clips):
      self.groups.setdefault(c["group"], i)
    self.loop = False
    self.info = ""
    self.last_title = ""
    self.m = self.sim.m
    # A separate render state keeps camera updates out of the physics loop.
    self.d = mj.MjData(self.m)
    self.m.vis.global_.fovy = 37
    self.m.vis.headlight.ambient[:] = [0.63, 0.65, 0.69]
    self.m.light_type[:] = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    self.m.light_diffuse[:] = [[0.54, 0.56, 0.60], [0.31, 0.32, 0.34]]
    self.m.light_specular[:] = [[0.30, 0.31, 0.33], [0.12, 0.14, 0.17]]
    self.m.geom("floor").rgba[:] = [0.48, 0.49, 0.50, 1]
    self.m.vis.map.fogstart = 2
    self.m.vis.map.fogend = 6
    self.m.vis.rgba.fog[:] = [0.81, 0.85, 0.90, 1.0]
    self.opt = mj.MjvOption()
    self.opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    self.opt.sitegroup[:] = 0
    self.cam = mj.MjvCamera()
    self.scene = mj.MjvScene(self.m, maxgeom=512)
    self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
    self.scene.flags[mj.mjtRndFlag.mjRND_FOG] = True
    self.mouse_xy = (0, 0)
    self.speed = SPEEDS.index(1.0)
    self.paused = False
    self.navigation = False
    self.capture = None
    self.reset_camera()
    self.select(0)

  def reset_camera(self):
    self.cam.azimuth = 146
    self.cam.elevation = -12
    self.cam.distance = 3.85
    self.dirty = True

  def reload(self):
    try:
      directory = self.folder or default_run()
      cfg = json.loads((directory / "config.json").read_text(encoding="utf8"))
      for key in ("task_id", "dataset", "source", "joints", "dt", "solver_iterations", "ls_iterations"):
        if cfg[key] != self.sim.cfg[key]:
          raise ValueError(f"Incompatible simulation setting: {key}")
      actor = Actor(directory / "latest.pt", cfg)
      if actor.step < self.sim.actor.step:
        raise ValueError("Ignoring an older checkpoint")
    except Exception as exc:
      print(f"Could not reload policy: {exc}", flush=True)
      self.info = "新存档未就绪或配置不匹配，沿用当前权重"
      return
    self.sim.dir, self.sim.cfg, self.sim.actor = directory, cfg, actor
    self.info = ""
    self.select(self.index)

  def select(self, index):
    self.index = index % len(self.clips)
    self.clip = self.clips[self.index]
    self.title = self.clip.get("title", "向前行走")
    self.sim.reset(self.clip["id"])
    self.turn = TurnJudge(self.sim) if self.clip["id"] == "F07" else None
    self.turn_report = None
    self.previous_turn = None
    self.stop = None
    self.reason = ""
    self.err = 0.0
    self.subframe = 0.0
    self.dirty = True

  @property
  def frame(self):
    return self.sim.t

  def tick(self):
    if self.frame + 1 == self.clip["frames"]:
      carry = self.subframe
      # A terminal-only verdict could otherwise disappear after 20 ms.
      previous = self.turn_label() if self.loop and self.turn is not None else None
      self.select(self.index if self.loop else self.index + 1)
      self.previous_turn = previous
      self.subframe = carry
      return
    q = self.turn.tick() if self.turn is not None else self.sim.tick()
    r = self.sim.seq["ref"][self.frame]
    self.err = float(np.abs(q[7:] - r[7:]).mean() * 180 / np.pi)
    if self.stop is None:
      height = abs(q[2] - r[2]) > 0.25
      tilt = abs(2 * (q[4:6] @ q[4:6] - r[4:6] @ r[4:6])) > 0.8
      if height or tilt:
        self.stop = self.frame
        self.reason = "高度、倾斜" if height and tilt else "高度" if height else "倾斜"
    if self.turn is not None:
      report = self.turn_report = self.turn.result()
      missed = (report["phase"] == "landed" and not report["twist_pass"]) or (
        report["phase"] == "finished" and not report["passed"]
      )
      if self.stop is None and missed:
        self.stop = self.frame
        self.reason = self.turn_failure()
    self.dirty = True

  def turn_failure(self):
    reasons = self.turn_report["reasons"]
    return next((msg for code, msg in TURN_FAILURES.items() if code in reasons), "末跳未通过")

  def turn_label(self):
    r = self.turn_report
    if not r or r["phase"] == "before":
      if self.previous_turn is not None:
        label, color = self.previous_turn
        return "上一轮   ·   " + label, color
      return "末跳目标 360°   ·   双脚离地开始计数", MUTED
    # Never round an incomplete turn up to 360° in the display.
    yaw = r["air_yaw_deg"]
    degrees = yaw if r["twist_pass"] else np.trunc(yaw * 10) / 10
    label = f"末跳空中净转角   {degrees:.1f}° / 360°"
    if r["phase"] == "air":
      return label + "   ·   腾空中", BLUE
    if not r["twist_pass"]:
      return label + "   ·   " + self.turn_failure(), AMBER
    if r["phase"] != "finished":
      return label + "   ·   检查落地", BLUE
    if self.stop is not None or not r["passed"]:
      return label + "   ·   整段未通过", AMBER
    return label + "   ·   整段通过", BLUE

  def advance(self, delta):
    self.subframe += delta * self.fps * SPEEDS[self.speed]
    n = int(self.subframe)
    self.subframe -= n
    for _ in range(n):
      self.tick()

  def key(self, w, key, scancode, action, mods):
    if action != glfw.PRESS:
      return
    self.navigation = True
    if key == glfw.KEY_ESCAPE:
      glfw.set_window_should_close(w, True)
    elif key == glfw.KEY_F5:
      self.reload()
      self.paused = False
    elif key in GROUP_SHORTCUTS:
      group = GROUP_SHORTCUTS[key]
      if group in self.groups:
        self.select(self.groups[group])
        self.paused = False
    elif key == glfw.KEY_K:
      self.select(next(i for i, c in enumerate(self.clips) if c["id"] == "show-spin"))
      self.paused = False
    elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
      self.select(self.index + (1 if key == glfw.KEY_RIGHT else -1))
    elif key == glfw.KEY_L:
      self.loop = not self.loop
    elif key == glfw.KEY_SPACE:
      self.paused = not self.paused
    elif key == glfw.KEY_R:
      self.select(self.index)
      self.paused = False
    elif key in (glfw.KEY_MINUS, glfw.KEY_DOWN, glfw.KEY_KP_SUBTRACT):
      self.speed = max(0, self.speed - 1)
    elif key in (glfw.KEY_EQUAL, glfw.KEY_UP, glfw.KEY_KP_ADD):
      self.speed = min(len(SPEEDS) - 1, self.speed + 1)
    elif key == glfw.KEY_PERIOD:
      self.paused = True
      self.tick()
    elif key == glfw.KEY_HOME:
      self.reset_camera()
    elif key == glfw.KEY_S:
      self.capture = f"{self.clip['id']}_frame{self.frame:04d}_{time.time_ns()}.png"
    self.dirty = True

  def mouse(self, w, x, y):
    ox, oy = self.mouse_xy
    self.mouse_xy = x, y
    if glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT):
      h = max(glfw.get_window_size(w)[1], 1)
      mj.mjv_moveCamera(
        self.m,
        mj.mjtMouse.mjMOUSE_ROTATE_H,
        (x - ox) / h,
        (y - oy) / h,
        self.scene,
        self.cam,
      )
      self.dirty = True

  def scroll(self, w, x, y):
    self.cam.distance = np.clip(self.cam.distance * 0.90**y, 0.6, 16)
    self.dirty = True

  def scene_at_frame(self):
    self.d.qpos[:] = self.sim.d.qpos
    mj.mj_forward(self.m, self.d)
    # Move only the camera. The ground grid is fixed to world coordinates.
    self.cam.lookat[:2] = self.d.qpos[:2]
    self.cam.lookat[2] = max(0.42, np.max(self.d.xpos[1:, 2]) * 0.5 + 0.06)
    mj.mjv_updateScene(
      self.m, self.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene
    )
    for axis in range(2):
      for line in range(-10, 11):
        p = np.round(self.cam.lookat)
        p[2] = 0.0002
        p[axis] += line
        dims = np.array([12, 12, 0.0001])
        dims[axis] = 0.002
        mj.mjv_initGeom(
          self.scene.geoms[self.scene.ngeom],
          mj.mjtGeom.mjGEOM_BOX,
          dims,
          p,
          np.eye(3).ravel(),
          np.array([0.40, 0.46, 0.52, 1], np.float32),
        )
        self.scene.ngeom += 1

  def panels(self, width, k):
    top = Image.new("RGB", (width, round(70 * k)), INK)
    bottom = Image.new("RGB", (width, round(100 * k)), INK)
    pad = round(24 * k)
    n = self.clip["frames"]

    def txt(x, y, s, color=TEXT, size=17, anchor="lm"):
      dr.text(
        (x, round(y * k)),
        s,
        font=font(round(size * k), size >= 20),
        fill=color,
        anchor=anchor,
      )

    dr = ImageDraw.Draw(top)
    txt(pad, 24, "玄盾 B93   /   PLAY", TEXT, 21)
    txt(
      pad,
      50,
      f"实时推理   ·   {self.sim.actor.step:,} 步   ·   {self.fps:g} Hz",
      BLUE,
      15,
    )
    txt(
      width // 2,
      24,
      GROUPS[self.clip["group"]] + "    /    " + self.title,
      TEXT,
      21,
      "mm",
    )
    if self.turn is not None:
      label, color = self.turn_label()
      txt(width // 2, 50, label, color, 15, "mm")
    else:
      txt(
        width // 2,
        50,
        f"第 {self.index + 1:02d} / {len(self.clips)} 段    ·    本机单环境    ·    标称参数",
        MUTED,
        15,
        "mm",
      )
    txt(
      width - pad,
      24,
      ("单段循环" if self.loop else "顺序播放")
      + "   "
      + ("暂停" if self.paused else "播放")
      + f"   {SPEEDS[self.speed]:g}×",
      BLUE,
      19,
      "rm",
    )
    txt(width - pad, 50, f"当前关节平均误差   {self.err:.2f}°", MUTED, 15, "rm")
    dr = ImageDraw.Draw(bottom)
    txt(
      pad,
      20,
      f"{self.frame / self.fps:.2f} / {(n - 1) / self.fps:.2f} s    ·    {self.frame} 帧",
    )
    first = "首次未达标" if self.turn is not None else "首次超限"
    msg = self.info or (
      f"{first}   {self.stop / self.fps:.2f} s   {self.reason}"
      if self.stop is not None
      else "当前未触发高度或倾斜阈值"
    )
    txt(
      width - pad,
      20,
      msg,
      AMBER if self.stop is not None or self.info else BLUE,
      16,
      "rm",
    )
    y = round(39 * k)
    dr.line((pad, y, width - pad, y), fill="#3A4C66", width=max(2, round(4 * k)))
    dx = (width - 2 * pad) / (n - 1)
    dr.line((pad, y, pad + self.frame * dx, y), fill=BLUE, width=max(2, round(4 * k)))
    if self.stop is not None:
      dr.line(
        (pad + self.stop * dx, y, pad + self.frame * dx, y),
        fill=AMBER,
        width=max(2, round(4 * k)),
      )
    txt(
      width // 2,
      60,
      group_legend(self.groups),
      TEXT,
      15,
      "mm",
    )
    txt(
      width // 2,
      83,
      "← → 动作    空格 暂停    L 循环    R 重播    ↑ ↓ 调速    . 单帧    K 回旋踢    F5 最新权重    Home 镜头复位    S 截图",
      MUTED,
      14,
      "mm",
    )
    return top, bottom

  def draw(self, w, ctx):
    title = f"玄盾 B93   |   Play   |   Step {self.sim.actor.step:,}   |   {self.title}"
    if title != self.last_title:
      glfw.set_window_title(w, title)
      self.last_title = title
    width, height = glfw.get_framebuffer_size(w)
    if not width or not height:
      return
    self.scene_at_frame()
    k = max(0.45, min(width / 1250, height / 775, 1.65))
    top, bottom = self.panels(width, k)
    view = mj.MjrRect(
      0, bottom.height, width, max(1, height - top.height - bottom.height)
    )
    # The full B93 mesh has over a million triangles. Keep all its geometry,
    # but reserve the extra shadow pass for inspection and screenshots.
    self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.paused or bool(self.capture)
    mj.mjr_render(view, self.scene, ctx)
    for image, y in [(top, height - top.height), (bottom, 0)]:
      pixels = np.asarray(image)[::-1].ravel()
      mj.mjr_drawPixels(pixels, None, mj.MjrRect(0, y, width, image.height), ctx)
    if self.capture:
      buf = np.empty((height, width, 3), np.uint8)
      mj.mjr_readPixels(buf, None, mj.MjrRect(0, 0, width, height), ctx)
      path = ROOT / "logs/screenshots" / self.capture
      path.parent.mkdir(parents=True, exist_ok=True)
      Image.fromarray(buf[::-1]).save(path)
      print(path, flush=True)
      self.capture = None
    glfw.swap_buffers(w)
    self.dirty = False

  def run(self):
    if not glfw.init():
      raise RuntimeError("GLFW initialization failed")
    try:
      glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
      glfw.window_hint(glfw.SAMPLES, 2)
      screen = glfw.get_video_mode(glfw.get_primary_monitor()).size
      width = min(int(screen.width * 0.91), 1920)
      height = min(int(screen.height * 0.85), 1200)
      w = glfw.create_window(
        width, height, "玄盾 B93   /   SuperMimic   ·   实时策略", None, None
      )
      if not w:
        raise RuntimeError("No OpenGL window")
      glfw.set_window_size_limits(w, 850, 530, glfw.DONT_CARE, glfw.DONT_CARE)
      glfw.make_context_current(w)
      glfw.swap_interval(1)
      ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_100)
      try:
        glfw.set_key_callback(w, self.key)
        glfw.set_cursor_pos_callback(w, self.mouse)
        glfw.set_scroll_callback(w, self.scroll)
        glfw.set_framebuffer_size_callback(w, lambda *_: setattr(self, "dirty", True))
        glfw.set_window_pos(
          w, (screen.width - width) // 2, (screen.height - height) // 2
        )
        self.draw(w, ctx)
        glfw.show_window(w)
        last = time.monotonic()
        while not glfw.window_should_close(w):
          now = time.monotonic()
          if (
            not self.navigation
            and not self.paused
            and not glfw.get_window_attrib(w, glfw.ICONIFIED)
          ):
            self.advance(min(now - last, 0.25))
          self.navigation = False
          last = now
          if self.dirty:
            self.draw(w, ctx)
          glfw.wait_events_timeout(0.025 if self.paused else 0.002)
      finally:
        ctx.free()
        glfw.destroy_window(w)
    finally:
      glfw.terminate()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "folder",
    type=Path,
    nargs="?",
    help="Directory containing latest.pt and config.json (default: latest run, then checkpoints/latest)",
  )
  parser.add_argument("--motion", help="Start at a motion ID from the manifest, e.g. F04")
  parser.add_argument("--loop", action="store_true", help="Repeat the selected motion")
  args = parser.parse_args()
  player = Play(args.folder)
  if args.motion:
    indices = {clip["id"]: i for i, clip in enumerate(player.clips)}
    if args.motion not in indices:
      parser.error(f"Unknown motion {args.motion!r}. Available IDs: {', '.join(indices)}")
    player.select(indices[args.motion])
  player.loop = args.loop
  player.run()
