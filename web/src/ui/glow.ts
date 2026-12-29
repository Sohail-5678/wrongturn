/** Draws glowing lines and dots with WebGL, or on a plain canvas where that is missing. Everything that moves goes through here. */

export type Colour = readonly [r: number, g: number, b: number]
export const ICE: Colour = [0.72, 0.84, 1]
export const BONE: Colour = [0.93, 0.92, 0.88]
export const EMBER: Colour = [1, 0.3, 0.14]

const FLOATS = 8 // x0 y0 x1 y1 half-width r g b

export class Glow {
  readonly gl: WebGL2RenderingContext | null
  private readonly plain: CanvasRenderingContext2D | null = null
  width = 0
  height = 0
  private program!: WebGLProgram
  private array!: WebGLVertexArrayObject
  private buffer!: WebGLBuffer
  private data = new Float32Array(4096 * FLOATS)
  private count = 0

  constructor(readonly canvas: HTMLCanvasElement) {
    this.gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: 'high-performance' })
    if (this.gl) {
      this.setup(this.gl)
      canvas.addEventListener('webglcontextlost', (e) => e.preventDefault()) // phones take the graphics away now and then
      canvas.addEventListener('webglcontextrestored', () => this.setup(this.gl!))
    } else this.plain = canvas.getContext('2d')
  }

  private setup(gl: WebGL2RenderingContext): void {
    this.program = compile(gl, VERTEX, FRAGMENT)
    this.array = gl.createVertexArray()!
    this.buffer = gl.createBuffer()!
    gl.bindVertexArray(this.array)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer)
    ;[[0, 4, 0], [1, 1, 16], [2, 3, 20]].forEach(([slot, size, offset]) => {
      gl.enableVertexAttribArray(slot)
      gl.vertexAttribPointer(slot, size, gl.FLOAT, false, FLOATS * 4, offset)
      gl.vertexAttribDivisor(slot, 1)
    })
  }

  /** Match the canvas to its size on screen and start a new frame. */
  begin(): void {
    const { canvas, gl } = this
    const ratio = Math.min(devicePixelRatio || 1, 2)
    const w = canvas.clientWidth
    const h = canvas.clientHeight
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio)
      canvas.height = Math.round(h * ratio)
    }
    this.width = w
    this.height = h
    this.count = 0
    if (!gl) {
      this.plain?.setTransform(ratio, 0, 0, ratio, 0, 0)
      return this.plain?.clearRect(0, 0, w, h)
    }
    gl.viewport(0, 0, canvas.width, canvas.height)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE) // light adds up, like on film
  }

  line(x0: number, y0: number, x1: number, y1: number, half: number, [r, g, b]: Colour, light: number): void {
    if (light < 0.002) return
    if ((this.count + 1) * FLOATS > this.data.length) {
      const bigger = new Float32Array(this.data.length * 2)
      bigger.set(this.data)
      this.data = bigger
    }
    this.data.set([x0, y0, x1, y1, half, r * light, g * light, b * light], this.count++ * FLOATS)
  }

  dot(x: number, y: number, radius: number, colour: Colour, light: number): void {
    this.line(x, y, x, y, radius, colour, light)
  }

  end(): void {
    const { gl } = this
    if (!gl) return this.paint()
    gl.useProgram(this.program)
    gl.bindVertexArray(this.array)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer)
    gl.bufferData(gl.ARRAY_BUFFER, this.data.subarray(0, this.count * FLOATS), gl.DYNAMIC_DRAW)
    gl.uniform2f(gl.getUniformLocation(this.program, 'size'), this.width, this.height)
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count)
  }

  /** Without WebGL: the same lines and dots, less soft, but nothing is missing. */
  private paint(): void {
    const c = this.plain
    if (!c) return
    c.globalCompositeOperation = 'lighter'
    for (let i = 0; i < this.count; i++) {
      const [x0, y0, x1, y1, half, r, g, b] = this.data.subarray(i * FLOATS, (i + 1) * FLOATS)
      const light = Math.max(r, g, b)
      const dot = x0 === x1 && y0 === y1
      c.strokeStyle = `rgb(${(r / light) * 255} ${(g / light) * 255} ${(b / light) * 255} / ${Math.min(1, light)})`
      c.lineWidth = Math.max(1, half * (dot ? 1.3 : 1))
      c.lineCap = dot ? 'round' : 'butt'
      c.beginPath()
      c.moveTo(x0, y0)
      c.lineTo(x1 + (dot ? 0.01 : 0), y1)
      c.stroke()
    }
  }
}

export function compile(gl: WebGL2RenderingContext, vertex: string, fragment: string): WebGLProgram {
  const program = gl.createProgram()!
  for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const shader = gl.createShader(kind)!
    gl.shaderSource(shader, source.trim())
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? 'shader failed')
    gl.attachShader(program, shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? 'link failed')
  return program
}

const VERTEX = `#version 300 es
layout(location=0) in vec4 ends;
layout(location=1) in float half_;
layout(location=2) in vec3 light;
uniform vec2 size;
out vec2 at;
out vec3 colour;
flat out float len;
flat out float reach;
void main() {
  vec2 a = ends.xy, b = ends.zw, d = b - a;
  len = length(d);
  bool dot_ = len < 0.01;
  vec2 along = dot_ ? vec2(1, 0) : d / len;
  vec2 across = vec2(-along.y, along.x);
  reach = half_ * 3.0;                       // room for the glow around the line
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  float u = dot_ ? mix(-reach, reach, corner.x) : corner.x * len;
  float v = mix(-reach, reach, corner.y);
  at = vec2(dot_ ? u : 0.0, v) / half_;
  colour = light;
  vec2 p = a + along * u + across * v;
  gl_Position = vec4(p.x / size.x * 2.0 - 1.0, 1.0 - p.y / size.y * 2.0, 0, 1);
}`

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 at;
in vec3 colour;
flat in float len;
flat in float reach;
out vec4 result;
void main() {
  float d = length(at);
  float core = exp(-d * d * 4.0);
  float halo = exp(-d * d * 0.55) * 0.16;
  vec3 shine = colour * (core + halo);
  result = vec4(shine, max(shine.r, max(shine.g, shine.b))); // light without alpha is invisible on a Mac
}`
