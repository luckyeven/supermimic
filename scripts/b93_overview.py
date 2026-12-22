"""All live XuanDun environments. A single instanced draw, no new simulation."""

import ctypes
import math

import mujoco as mj
import numpy as np
from OpenGL import GL as gl
from OpenGL.GL.shaders import compileProgram, compileShader
from scipy.spatial import ConvexHull


def far_mesh(m):
  """Small support hull per *visual mesh*, in its own moving body coordinates."""
  cloud = []
  # Deterministic distribution of support directions. Preserve all six extrema.
  u = np.arange(42) + 0.5
  z = u / len(u) * 2 - 1
  phi = np.pi * (3 - np.sqrt(5)) * u
  r = np.sqrt(1 - z * z)
  directions = np.vstack(
    (np.eye(3), -np.eye(3), np.c_[r * np.sin(phi), r * np.cos(phi), z])
  )
  for g in range(m.ngeom):
    if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
      continue
    mesh = m.geom_dataid[g]
    off = m.mesh_vertadr[mesh]
    v = m.mesh_vert[off : off + m.mesh_vertnum[mesh]]
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[g])
    vertices = v @ rotation.reshape(3, 3).T + m.geom_pos[g]
    # Do not put all disjoint links in a common hull.
    subset = np.unique((vertices @ directions.T).argmax(axis=0))
    pts = vertices[subset]
    hull = ConvexHull(pts)
    triangles = pts[hull.simplices]
    normals = hull.equations[:, :3]
    mat = m.geom_matid[g]
    color = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[g, :3]
    pos = triangles.reshape(-1, 3)
    cloud.append(
      np.column_stack(
        (
          pos,
          normals.repeat(3, axis=0),
          np.broadcast_to(color, pos.shape),
          np.full(len(pos), m.geom_bodyid[g]),
        )
      )
    )
  return np.ascontiguousarray(np.concatenate(cloud), dtype=np.float32)


VERTEX = """#version 330 core
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 albedo;
layout(location=3) in float link;
uniform sampler2D transforms;
uniform mat4 view;
out vec3 color;
void main(){
    int base = int(link)*3;
    int i = gl_InstanceID;
    vec4 a = texelFetch(transforms, ivec2(base,i),0);
    vec4 b = texelFetch(transforms, ivec2(base+1,i),0);
    vec4 c = texelFetch(transforms, ivec2(base+2,i),0);
    vec4 v = vec4(pos,1.);
    vec3 p = vec3(dot(a,v),dot(b,v),dot(c,v));
    vec3 n = vec3(dot(a.xyz,normal),dot(b.xyz,normal),dot(c.xyz,normal));
    float key = max(0.,dot(n,normalize(vec3(.5,-.5,1.))));
    float edge = pow(max(0.,dot(n,normalize(vec3(-.6,.4,.7)))),4.);
    color = albedo*(.60+key*1.31) + vec3(.11,.17,.21)*edge;
    gl_Position = view*vec4(p,1.);
}
"""
FRAGMENT = """#version 330 core
in vec3 color;
out vec4 result;
void main(){ result = vec4(color,1.); }
"""
FLOOR_VERT = """#version 330 core
uniform mat4 view;
uniform vec2 extent;
out vec2 xy;
void main(){
    vec2 q[4]=vec2[4](vec2(-1.,-1.),vec2(1.,-1.),vec2(-1.,1.),vec2(1.,1.));
    xy=q[gl_VertexID]*extent;
    gl_Position=view*vec4(xy,-.008,1.);
}
"""
FLOOR_FRAG = """#version 330 core
in vec2 xy;
uniform vec2 tile;
uniform vec2 size;
uniform int count;
out vec4 result;
void main(){
    vec2 u=vec2(-xy.x,xy.y)/tile + size*.5;
    vec2 cell=floor(u);
    if(any(lessThan(cell,vec2(0))) || any(greaterThanEqual(cell,size))) discard;
    float idx = cell.x*size.y+cell.y;
    if(idx>=float(count)) discard;
    vec2 t=fract(u)-.5;
    vec2 line=(.50-abs(t))/max(fwidth(u), vec2(0.0001));
    float grid=1.-smoothstep(0.,.71,min(line.x,line.y));
    float border = mod(cell.x+cell.y,2.);
    float shadow = exp(-dot(t,t)*16.);
    vec3 base=mix(vec3(.84,.875,.906), vec3(.80,.846,.886), border);
    result = vec4(base - .060*grid - .083*shadow,1.);
}
"""


class Field:
  """Shared GPU buffers and a batch of independent CPU forward kinematics."""

  def __init__(self, model, n):
    self.n = n
    self.m = model
    self.data = mj.MjData(model)
    self.matrices = np.empty((n, model.nbody, 3, 4), np.float32)
    self.mesh = far_mesh(model)
    self.body = compileProgram(
      compileShader(VERTEX, gl.GL_VERTEX_SHADER),
      compileShader(FRAGMENT, gl.GL_FRAGMENT_SHADER),
    )
    self.floor = compileProgram(
      compileShader(FLOOR_VERT, gl.GL_VERTEX_SHADER),
      compileShader(FLOOR_FRAG, gl.GL_FRAGMENT_SHADER),
    )
    self.vao = gl.glGenVertexArrays(1)
    self.vbo = gl.glGenBuffers(1)
    gl.glBindVertexArray(self.vao)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
    gl.glBufferData(gl.GL_ARRAY_BUFFER, self.mesh.nbytes, self.mesh, gl.GL_STATIC_DRAW)
    for slot, dim in enumerate((3, 3, 3, 1)):
      gl.glEnableVertexAttribArray(slot)
      gl.glVertexAttribPointer(
        slot, dim, gl.GL_FLOAT, False, 40, ctypes.c_void_p(slot * 12)
      )
    gl.glBindVertexArray(0)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
    self.texture = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
    for param in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
      gl.glTexParameteri(gl.GL_TEXTURE_2D, param, gl.GL_NEAREST)
    gl.glTexImage2D(
      gl.GL_TEXTURE_2D,
      0,
      gl.GL_RGBA32F,
      model.nbody * 3,
      n,
      0,
      gl.GL_RGBA,
      gl.GL_FLOAT,
      None,
    )
    gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
    self.tile = np.array([2.57, 2.44])
    self.frame = -1
    self.dims = None
    self.reset()

  def reset(self):
    self.zoom = 1.0
    self.pan = np.zeros(2)
    self.yaw = 0.0
    self.pitch = 49.0

  def layout(self, w, h):
    # Choose a nearly full rectangle with enough screen height per row.
    aspect = max(1, w - 30) / max(1, h - 112) * self.tile[0] * 0.755 / self.tile[1]

    def cost(cols):
      rows = math.ceil(self.n / cols)
      return abs(math.log(cols / rows / aspect)) + 3.0 * (rows * cols - self.n) / self.n

    self.cols = min(range(1, self.n + 1), key=cost)
    self.rows = math.ceil(self.n / self.cols)
    i = np.arange(self.n)
    self.xy = (
      np.column_stack(
        ((self.rows - 1) * 0.5 - i // self.cols, i % self.cols - (self.cols - 1) * 0.5)
      )
      * self.tile
    )
    self.extent = self.tile * [self.rows, self.cols] * 0.5
    self.dims = (w, h)
    self.frame = -1

  def upload(self, q, step):
    # q is NEVER written. Spread independent worlds on a presentation grid;
    # keep the simulator's actual z, root orientation and every hinge position.
    d = self.data
    d.qpos[:2] = 0
    for i, pose in enumerate(q):
      d.qpos[2:] = pose[2 : self.m.nq]
      mj.mj_kinematics(self.m, d)
      self.matrices[i, :, :, :3] = d.xmat.reshape(-1, 3, 3)
      self.matrices[i, :, :, 3] = d.xpos
    self.matrices[:, :, :2, 3] += self.xy[:, None, :]
    gl.glTexSubImage2D(
      gl.GL_TEXTURE_2D,
      0,
      0,
      0,
      self.m.nbody * 3,
      self.n,
      gl.GL_RGBA,
      gl.GL_FLOAT,
      self.matrices,
    )
    self.frame = step

  def transform(self, w, h):
    a, e = np.deg2rad([self.yaw, self.pitch])
    c, s = np.cos(a), np.sin(a)
    ce, se = np.cos(e), np.sin(e)
    basis = np.array([[-s, c, 0], [-se * c, -se * s, ce], [-ce * c, -ce * s, -se]])
    bounds = abs(basis) @ np.r_[self.extent, 1.10]
    self.ppm = (
      min(max(1, w - 30) / (2 * bounds[0]), max(1, h - 112) / (2 * bounds[1]))
      * self.zoom
    )
    mat = np.eye(4)
    mat[:3, :3] = (
      basis
      * np.array([2 * self.ppm / w, 2 * self.ppm / h, 1 / (bounds[2] + 4)])[:, None]
    )
    mat[:3, 3] = -mat[:3, :3] @ np.array([0, 0, 0.82])
    mat[:2, 3] += self.pan
    self.view = mat
    return mat.astype(np.float32)

  def pick(self, x, y):
    # Select the nearest projected body centre, including the partial last row.
    v = self.view
    pts = self.matrices[:, 1, :, 3] @ v[:2, :3].T + v[:2, 3]
    dist = (pts - [2 * x - 1, 1 - 2 * y]) * np.array(self.dims) / 2
    r2 = np.sum(dist * dist, axis=1)
    i = int(r2.argmin())
    return i if r2[i] < (self.ppm * 1.6) ** 2 else None

  def draw(self, w, h, q, step):
    if self.dims != (w, h):
      self.layout(w, h)
    mat = self.transform(w, h)
    gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
    try:
      gl.glViewport(0, 0, w, h)
      gl.glDisable(gl.GL_SCISSOR_TEST)
      gl.glDisable(gl.GL_BLEND)
      gl.glDisable(gl.GL_CULL_FACE)
      gl.glEnable(gl.GL_DEPTH_TEST)
      gl.glDepthMask(True)
      gl.glDepthFunc(gl.GL_LEQUAL)
      gl.glClearColor(0.69, 0.748, 0.80, 1.0)
      gl.glClearDepth(1.0)
      gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
      gl.glBindVertexArray(self.vao)
      gl.glUseProgram(self.floor)
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(self.floor, "view"), 1, True, mat)
      gl.glUniform2f(gl.glGetUniformLocation(self.floor, "extent"), *self.extent)
      gl.glUniform2f(gl.glGetUniformLocation(self.floor, "size"), self.rows, self.cols)
      gl.glUniform2f(gl.glGetUniformLocation(self.floor, "tile"), *self.tile)
      gl.glUniform1i(gl.glGetUniformLocation(self.floor, "count"), self.n)
      gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
      gl.glUseProgram(self.body)
      gl.glActiveTexture(gl.GL_TEXTURE0)
      gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
      if self.frame != step:
        self.upload(q, step)
      gl.glUniform1i(gl.glGetUniformLocation(self.body, "transforms"), 0)
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(self.body, "view"), 1, True, mat)
      gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, len(self.mesh), self.n)
    finally:
      gl.glUseProgram(0)
      gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
      gl.glBindVertexArray(0)
      gl.glPopAttrib()

  def close(self):
    gl.glDeleteProgram(self.body)
    gl.glDeleteProgram(self.floor)
    gl.glDeleteBuffers(1, [self.vbo])
    gl.glDeleteVertexArrays(1, [self.vao])
    gl.glDeleteTextures([self.texture])
