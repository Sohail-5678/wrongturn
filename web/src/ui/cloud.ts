/**
 * The loading picture: every weight of the model is one point. The bytes that arrive over the
 * network are the picture, so what you see is the real download, layer by layer.
 * When it is done, the points fall into the line that the agent's run is drawn on.
 */
import { matrixShapes, type Config } from '../engine/model'
import { compile } from './glow'

const ROW = 1024 // the bytes are kept in a texture this wide

interface Sheet {
  first: number
  inputs: number
  outputs: number
  tall: boolean // stored tall, drawn lying down
  x: number
  z: number
  floor: number
}

export class Cloud {
  readonly total: number
  private readonly program: WebGLProgram
  private readonly texture: WebGLTexture
  private readonly sheets: Sheet[] = []
  private readonly bytes: Uint8Array
  private readonly vao: WebGLVertexArrayObject
  private readonly at = new Map<string, WebGLUniformLocation | null>()
  private sent = 0
  skip = 1 // draw every weight, or every second one on slow machines

  constructor(private readonly gl: WebGL2RenderingContext, c: Config) {
    const shapes = matrixShapes(c)
    let first = 0
    shapes.forEach(([inputs, outputs], i) => {
      const part = (i - 1) % 6 // q k v o up down
      const inside = i > 0 && i < shapes.length - 1
      const floor = i === 0 ? 0 : inside ? 1 + Math.floor((i - 1) / 6) : 1 + c.layers
      const small = inside && part < 4
      this.sheets.push({
        first, inputs, outputs, floor, tall: inputs > outputs,
        x: small ? (part - 1.5) * 1.08 : 0,
        z: !inside ? 0 : small ? 1.12 : part === 4 ? 0 : -1.12,
      })
      first += inputs * outputs
    })
    this.total = first
    this.bytes = new Uint8Array(ROW * Math.ceil(first / ROW)).fill(128)
    this.program = compile(gl, VERTEX, FRAGMENT)
    this.vao = gl.createVertexArray()!
    this.texture = gl.createTexture()!
    gl.bindTexture(gl.TEXTURE_2D, this.texture)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, ROW, this.bytes.length / ROW, 0, gl.RED, gl.UNSIGNED_BYTE, this.bytes)
    for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.NEAREST)
  }

  /** New bytes have arrived. `from` counts weights, not file bytes. */
  add(from: number, part: Uint8Array): void {
    for (let i = 0; i < part.length; i++) this.bytes[from + i] = part[i] ^ 128 // signed byte to 0..255
    this.sent = Math.max(this.sent, from + part.length)
    const { gl } = this
    const y0 = Math.floor(from / ROW)
    const y1 = Math.ceil(this.sent / ROW)
    if (y1 <= y0) return
    gl.bindTexture(gl.TEXTURE_2D, this.texture)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y0, ROW, y1 - y0, gl.RED, gl.UNSIGNED_BYTE, this.bytes, y0 * ROW)
  }

  private u(name: string): WebGLUniformLocation | null {
    if (!this.at.has(name)) this.at.set(name, this.gl.getUniformLocation(this.program, name))
    return this.at.get(name)!
  }

  /**
   * shown: how many weights to draw. fold: 0 is the network, 1 is the line.
   * line: where the points end up, in pixels: left, right, y.
   */
  draw(width: number, height: number, time: number, shown: number, fold: number, line: [number, number, number]): void {
    const { gl } = this
    if (fold >= 1) return
    gl.useProgram(this.program)
    gl.bindVertexArray(this.vao)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, this.texture)
    gl.uniform1i(this.u('bytes'), 0)
    gl.uniform2f(this.u('size'), width, height)
    gl.uniform1f(this.u('turn'), 0.5 + time * 0.16)
    gl.uniform1f(this.u('fold'), fold)
    gl.uniform3f(this.u('line'), ...line)
    gl.uniform1f(this.u('pixel'), Math.min(devicePixelRatio || 1, 2))
    gl.uniform1f(this.u('dim'), Math.min(1.6, this.skip ** 0.6))
    const top = this.sheets[this.sheets.length - 1].floor
    for (const s of this.sheets) {
      const size = s.inputs * s.outputs
      const count = Math.floor(Math.min(size, Math.max(0, shown - s.first)) / this.skip)
      if (!count) continue
      gl.uniform4i(this.u('sheet'), s.first, s.inputs, s.outputs, this.skip)
      gl.uniform1i(this.u('tall'), s.tall ? 1 : 0)
      gl.uniform3f(this.u('place'), s.x, s.floor - top / 2, s.z)
      gl.drawArrays(gl.POINTS, 0, count)
    }
  }
}

const VERTEX = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D bytes;
uniform ivec4 sheet;          // first weight, inputs, outputs, draw every n-th
uniform int tall;
uniform vec3 place, line;
uniform vec2 size;
uniform float turn, fold, pixel, dim;
out float light;
out float sign_;
float hash(int n) {
  uint x = uint(n) * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return float((x >> 22u) ^ x) / 4294967295.0;
}
void main() {
  int id = gl_VertexID * sheet.w;
  int row = id / sheet.z, col = id - row * sheet.z, at = sheet.x + id;
  float w = texelFetch(bytes, ivec2(at & 1023, at >> 10), 0).r * 2.0 - 1.0;
  vec2 cell = vec2(float(col) - float(sheet.z) * 0.5, float(row) - float(sheet.y) * 0.5) / 128.0;
  if (tall == 1) cell = cell.yx;
  vec3 p = vec3(cell.x, 0, cell.y) + vec3(place.x, place.y * 0.62, place.z);
  p.y += w * 0.10;                                        // big weights stand out of the sheet
  float c = cos(turn), s = sin(turn);
  p.xz = mat2(c, -s, s, c) * p.xz;
  float tilt = 0.42;
  p.yz = mat2(cos(tilt), sin(tilt), -sin(tilt), cos(tilt)) * p.yz;
  float depth = 7.6 + p.z;
  float zoom = min(size.x * 0.92, size.y * 1.75);
  vec2 net = vec2(size.x * 0.5 + p.x / depth * zoom, size.y * 0.5 - p.y / depth * zoom);

  float a = hash(at), b = hash(at + 7919), k = clamp(fold * 1.7 - b * 0.7, 0.0, 1.0);
  k = k * k * (3.0 - 2.0 * k);
  float swing = sin(k * 3.14159) * (a - 0.5);
  vec2 goal = vec2(mix(line.x, line.y, a), line.z);
  vec2 q = mix(net, goal, k) + vec2(swing * 60.0, swing * 90.0);
  gl_Position = vec4(q.x / size.x * 2.0 - 1.0, 1.0 - q.y / size.y * 2.0, 0, 1);
  gl_PointSize = pixel * mix(clamp(zoom / depth / 128.0 * 0.9, 1.0, 2.4), 1.2, k);
  float strong = abs(w);
  light = dim * mix((0.05 + 0.95 * strong * strong) * mix(1.25, 0.55, clamp((depth - 6.0) / 3.4, 0.0, 1.0)), 0.05, k) * (1.0 - smoothstep(0.86, 1.0, fold));
  sign_ = w;
}`

const FRAGMENT = `#version 300 es
precision mediump float;
in float light;
in float sign_;
out vec4 result;
void main() {
  vec3 colour = sign_ > 0.0 ? vec3(0.80, 0.89, 1.0) : vec3(0.32, 0.47, 0.95);
  result = vec4(colour * light, max(colour.r, max(colour.g, colour.b)) * light);
}`
