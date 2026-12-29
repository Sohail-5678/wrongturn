/**
 * The same GPT as src/wrongturn/model.py, running in the browser on our own kernels.
 *
 * Every sequence has a slot with its cache: what the model has worked out for each token so far.
 * Rewinding a run means copying the first part of that cache into another slot. The model does
 * not have to read the history again, which is why hundreds of replays take seconds.
 */
import { Kernels } from './kernels'

export interface Config {
  vocab: number
  context: number
  layers: number
  heads: number
  width: number
}

/** Matrices are stored input-first: rows are inputs, columns are outputs. */
export interface Layer {
  q: number
  k: number
  v: number
  o: number
  up: number
  down: number
}
export const PARTS = ['q', 'k', 'v', 'o', 'up', 'down'] as const
export type Part = (typeof PARTS)[number]

export const round4 = (n: number) => (n + 3) & ~3

/** Weights travel as one signed byte each, plus one scale per row. This turns them back into floats. */
export function unpack(c: Config, file: ArrayBuffer): Float32Array {
  const shapes = matrixShapes(c)
  const rows = shapes.reduce((n, [r]) => n + r, 0)
  const total = shapes.reduce((n, [r, k]) => n + r * k, 0)
  if (file.byteLength !== rows * 4 + total) throw new Error('the model file has the wrong size')
  const scale = new Float32Array(file, 0, rows)
  const byte = new Int8Array(file, rows * 4)
  const out = new Float32Array(total)
  let row = 0
  let at = 0
  for (const [r, k] of shapes) {
    for (let i = 0; i < r; i++, row++) {
      const s = scale[row]
      for (let j = 0; j < k; j++, at++) out[at] = byte[at] * s
    }
  }
  return out
}

export function matrixShapes(c: Config): [rows: number, columns: number][] {
  const d = c.width
  const block: [number, number][] = [[d, d], [d, d], [d, d], [d, d], [d, 4 * d], [4 * d, d]]
  return [[c.vocab, d], ...Array.from({ length: c.layers }, () => block).flat(), [d, round4(c.vocab)]]
}

/** The true number of weights. The file rounds one matrix up to a multiple of four, for speed. */
export const countWeights = (c: Config) => 2 * c.vocab * c.width + c.layers * 12 * c.width ** 2

export class Model {
  readonly k: Kernels
  readonly headWidth: number
  readonly vocabRow: number
  readonly embed: number
  readonly layers: Layer[]
  readonly head: number
  readonly cos: Float32Array
  readonly sin: Float32Array
  private readonly slotFloats: number
  private readonly slots: number
  private readonly t: Record<'x' | 'h' | 'q' | 'k' | 'v' | 'y' | 'o' | 'u' | 's' | 'att' | 'logits', number>

  constructor(readonly c: Config, weights: Float32Array, readonly slotCount = 24, extraMegabytes = 0) {
    const { width: d, context, heads, layers } = c
    this.headWidth = d / heads
    this.vocabRow = round4(c.vocab)
    this.slotFloats = layers * 2 * context * d
    const floats = weights.length + slotCount * (this.slotFloats + 9 * d + this.vocabRow + 8) + 4 * context
    this.k = new Kernels(Math.ceil((floats * 4) / 1048576) + 2 + extraMegabytes)

    const start = this.k.alloc(weights.length)
    this.k.view(start, weights.length).set(weights)
    let at = start
    const next = ([r, k]: [number, number]) => {
      const here = at
      at += r * k * 4
      return here
    }
    const shapes = matrixShapes(c)
    this.embed = next(shapes[0])
    this.layers = Array.from({ length: layers }, (_, l) =>
      Object.fromEntries(PARTS.map((p, i) => [p, next(shapes[1 + l * 6 + i])])) as unknown as Layer)
    this.head = next(shapes[shapes.length - 1])

    this.slots = this.k.alloc(slotCount * this.slotFloats)
    const room = (n: number) => this.k.alloc(slotCount * n)
    this.t = { x: room(d), h: room(d), q: room(d), k: room(d), v: room(d), y: room(d), o: room(d), u: room(4 * d), s: room(1), att: this.k.alloc(context + 4), logits: room(this.vocabRow) }

    // rotary positions: each pair of numbers turns by an angle that depends on the position
    const half = this.headWidth / 2
    this.cos = new Float32Array(context * half)
    this.sin = new Float32Array(context * half)
    for (let p = 0; p < context; p++) {
      for (let i = 0; i < half; i++) {
        const angle = p * 10000 ** ((-2 * i) / this.headWidth)
        this.cos[p * half + i] = Math.cos(angle)
        this.sin[p * half + i] = Math.sin(angle)
      }
    }
  }

  /** Address of the saved keys (0) or values (1) for one slot, layer and attention head. */
  private saved(slot: number, layer: number, kind: 0 | 1, head: number): number {
    const { context } = this.c
    return this.slots + 4 * (slot * this.slotFloats + ((layer * 2 + kind) * this.c.heads + head) * context * this.headWidth)
  }

  /** Copy the first `length` tokens of one sequence into another slot. This is the rewind. */
  fork(from: number, to: number, length: number): void {
    const { layers, heads } = this.c
    const n = length * this.headWidth
    for (let l = 0; l < layers; l++) {
      for (const kind of [0, 1] as const) {
        for (let h = 0; h < heads; h++) {
          const a = this.saved(from, l, kind, h) >> 2
          this.k.f32.copyWithin(this.saved(to, l, kind, h) >> 2, a, a + n)
        }
      }
    }
  }

  /** Turn one row of head-sized pieces by the angle of position `p`. `way` is -1 to turn it back. */
  rotate(address: number, p: number, way = 1): void {
    const f = this.k.f32
    const half = this.headWidth / 2
    const r = p * half
    for (let h = 0, at = address >> 2; h < this.c.heads; h++, at += this.headWidth) {
      for (let i = 0; i < half; i++) {
        const cos = this.cos[r + i]
        const sin = this.sin[r + i] * way
        const a = f[at + i]
        const b = f[at + half + i]
        f[at + i] = a * cos - b * sin
        f[at + half + i] = a * sin + b * cos
      }
    }
  }

  /** Feed one token to each listed slot. Returns the scores for the next token, one row per slot. */
  step(slots: ArrayLike<number>, tokens: ArrayLike<number>, positions: ArrayLike<number>): Float32Array {
    const { k, t, headWidth } = this
    const { run, f32 } = k
    const { width: d, heads } = this.c
    const n = slots.length
    for (let i = 0; i < n; i++) {
      // Without this check a run that is too long would write into the memory of another run.
      if (positions[i] >= this.c.context) throw new Error(`a run cannot be longer than ${this.c.context} tokens`)
      const row = (this.embed >> 2) + tokens[i] * d
      f32.copyWithin((t.x >> 2) + i * d, row, row + d)
    }
    this.layers.forEach((w, l) => {
      run.norm(t.h, t.x, t.s, n, d)
      run.matmul(t.q, t.h, w.q, n, d, d)
      run.matmul(t.k, t.h, w.k, n, d, d)
      run.matmul(t.v, t.h, w.v, n, d, d)
      for (let i = 0; i < n; i++) {
        const p = positions[i]
        const row = i * d * 4
        this.rotate(t.q + row, p)
        this.rotate(t.k + row, p)
        for (let h = 0; h < heads; h++) {
          const part = row + h * headWidth * 4
          const keys = this.saved(slots[i], l, 0, h)
          const values = this.saved(slots[i], l, 1, h)
          f32.copyWithin((keys >> 2) + p * headWidth, (t.k + part) >> 2, ((t.k + part) >> 2) + headWidth)
          f32.copyWithin((values >> 2) + p * headWidth, (t.v + part) >> 2, ((t.v + part) >> 2) + headWidth)
          run.matmulT(t.att, t.q + part, keys, 1, headWidth, p + 1)
          run.softmax(t.att, p + 1, 1 / Math.sqrt(headWidth))
          run.matmul(t.y + part, t.att, values, 1, p + 1, headWidth)
        }
      }
      run.addMatmul(t.x, t.y, w.o, n, d, d)
      run.norm(t.h, t.x, t.s, n, d)
      run.matmul(t.u, t.h, w.up, n, d, 4 * d)
      run.reluSquared(t.u, t.u, n * 4 * d)
      run.addMatmul(t.x, t.u, w.down, n, 4 * d, d)
    })
    run.norm(t.h, t.x, t.s, n, d)
    run.matmul(t.logits, t.h, this.head, n, d, this.vocabRow)
    return k.view(t.logits, n * this.vocabRow)
  }
}
