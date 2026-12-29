/**
 * Learning in the browser: LoRA adapters trained with DPO, every gradient spelled out.
 *
 * Going forward, every layer keeps what it will need later. Going backward, each operation turns
 * "how should my output change" into "how should my input change". The big weights stay frozen.
 * Only the two thin matrices next to each one, A and B, collect gradients.
 *
 * src/wrongturn/learn.py does the same with PyTorch, and test/parity.test.ts checks that the
 * gradients agree.
 */
import { PARTS, round4, type Model, type Part } from './model'

export const RANK = 4

export interface LoraShape {
  layer: number
  part: Part
  inputs: number
  outputs: number
  a: number // where A (inputs × rank) starts in the flat list of numbers
  b: number // where B (rank × outputs) starts
}

export function loraShapes(width: number, layers: number): { shapes: LoraShape[]; size: number } {
  const shapes: LoraShape[] = []
  let at = 0
  for (let layer = 0; layer < layers; layer++) {
    for (const part of PARTS) {
      const inputs = part === 'down' ? 4 * width : width
      const outputs = part === 'up' ? 4 * width : width
      shapes.push({ layer, part, inputs, outputs, a: at, b: at + inputs * RANK })
      at += (inputs + outputs) * RANK
    }
  }
  return { shapes, size: at }
}

/** A starts random, B starts at zero, so a new adapter changes nothing until it has learned something. */
export function newLora(width: number, layers: number, normal: () => number): Float32Array {
  const { shapes, size } = loraShapes(width, layers)
  const out = new Float32Array(size)
  for (const s of shapes) for (let i = 0; i < s.inputs * RANK; i++) out[s.a + i] = normal() / Math.sqrt(s.inputs)
  return out
}

interface Kept {
  h1: number // input to attention, after the norm
  s1: number
  x1: number // sum before the first norm
  q: number
  k: number
  v: number
  p: number // attention weights
  y: number // attention output, before the last projection
  h2: number
  s2: number
  x2: number
  u: number // feed-forward, before the activation
  a: number // and after it
  low: Record<Part, number> // input · A, for each adapter
}

export class Trainer {
  readonly shapes: LoraShape[]
  readonly size: number
  private readonly lora: number
  private readonly grad: number
  private readonly keep: Kept[]
  private readonly tmp: Record<'x' | 'f' | 'sf' | 'logits' | 'g' | 'gy' | 'gq' | 'gk' | 'gv' | 'gh' | 'gu' | 'low' | 'heads' | 'headsB' | 'headsC' | 'gp', number>
  private n = 0

  constructor(private readonly m: Model, private readonly longest: number) {
    const { k, c } = m
    const d = c.width
    const n = round4(longest)
    this.longest = n
    const spec = loraShapes(d, c.layers)
    this.shapes = spec.shapes
    this.size = spec.size
    this.lora = k.alloc(this.size)
    this.grad = k.alloc(this.size)
    const row = (w: number) => k.alloc(n * w)
    this.keep = Array.from({ length: c.layers }, () => ({
      h1: row(d), s1: row(1), x1: row(d), q: row(d), k: row(d), v: row(d), p: k.alloc(c.heads * n * n), y: row(d),
      h2: row(d), s2: row(1), x2: row(d), u: row(4 * d), a: row(4 * d),
      low: Object.fromEntries(PARTS.map((p) => [p, row(RANK)])) as Record<Part, number>,
    }))
    this.tmp = {
      x: row(d), f: row(d), sf: row(1), logits: row(m.vocabRow), g: row(d), gy: row(d), gq: row(d), gk: row(d), gv: row(d),
      gh: row(d), gu: row(4 * d), low: row(RANK), heads: row(d), headsB: row(d), headsC: row(d), gp: k.alloc(n * n),
    }
  }

  /** Room this needs on top of the model itself, in megabytes. */
  static megabytes(width: number, layers: number, heads: number, longest: number, vocab: number): number {
    const n = round4(longest)
    const floats = layers * (n * (19 * width + 30) + heads * n * n) + n * (18 * width + round4(vocab) + 16) + n * n
    return Math.ceil((floats * 4 + loraShapes(width, layers).size * 8) / 1048576) + 1
  }

  set(lora: Float32Array): void {
    this.m.k.view(this.lora, this.size).set(lora)
  }

  clear(): void {
    this.m.k.view(this.grad, this.size).fill(0)
  }

  gradient(): Float32Array {
    return this.m.k.view(this.grad, this.size).slice()
  }

  private shape(l: number, part: Part): LoraShape {
    return this.shapes[l * PARTS.length + PARTS.indexOf(part)]
  }

  /** y = x·W + (x·A)·B */
  private through(l: number, part: Part, y: number, x: number): void {
    const { run } = this.m.k
    const s = this.shape(l, part)
    const low = this.keep[l].low[part]
    run.matmul(y, x, this.m.layers[l][part], this.n, s.inputs, s.outputs)
    run.matmul(low, x, this.lora + s.a * 4, this.n, s.inputs, RANK)
    run.addMatmul(y, low, this.lora + s.b * 4, this.n, RANK, s.outputs)
  }

  /** The reverse: from the wanted change in y, collect gradients for A and B and add the wanted change in x. */
  private back(l: number, part: Part, gx: number, x: number, gy: number, fresh: boolean): void {
    const { run } = this.m.k
    const s = this.shape(l, part)
    const { low, headsC } = this.tmp
    run.accumulate(this.grad + s.b * 4, this.keep[l].low[part], gy, this.n, RANK, s.outputs)
    run.matmulT(low, gy, this.lora + s.b * 4, this.n, s.outputs, RANK)
    run.accumulate(this.grad + s.a * 4, x, low, this.n, s.inputs, RANK)
    const target = fresh ? gx : s.inputs === this.m.c.width ? headsC : gx
    run.matmulT(target, gy, this.m.layers[l][part], this.n, s.outputs, s.inputs)
    if (target !== gx) run.add(gx, target, this.n * s.inputs)
    // (gy·Bᵀ)·Aᵀ
    this.addLowTimesAT(gx, low, this.lora + s.a * 4, s.inputs)
  }

  private addLowTimesAT(gx: number, low: number, a: number, inputs: number): void {
    const f = this.m.k.f32
    const g = gx >> 2
    const lo = low >> 2
    const aa = a >> 2
    for (let i = 0; i < this.n; i++) {
      const l0 = f[lo + i * 4], l1 = f[lo + i * 4 + 1], l2 = f[lo + i * 4 + 2], l3 = f[lo + i * 4 + 3]
      for (let j = 0, r = aa, o = g + i * inputs; j < inputs; j++, r += 4, o++) {
        f[o] += l0 * f[r] + l1 * f[r + 1] + l2 * f[r + 2] + l3 * f[r + 3]
      }
    }
  }

  /** Reverse of the RMS norm. */
  private backNorm(gx: number, x: number, scales: number, gy: number): void {
    const f = this.m.k.f32
    const d = this.m.c.width
    for (let i = 0; i < this.n; i++) {
      const s = f[(scales >> 2) + i]
      const [a, b, c] = [(gx >> 2) + i * d, (x >> 2) + i * d, (gy >> 2) + i * d]
      let dot = 0
      for (let j = 0; j < d; j++) dot += f[b + j] * f[c + j]
      const pull = (dot * s * s * s) / d
      for (let j = 0; j < d; j++) f[a + j] += s * f[c + j] - pull * f[b + j]
    }
  }

  /** From rows of tokens to one block per attention head, and back again. */
  private split(to: number, from: number): void {
    const { heads, width: d } = this.m.c
    const hw = this.m.headWidth
    const f = this.m.k.f32
    for (let h = 0; h < heads; h++) {
      const block = (to >> 2) + h * this.longest * hw
      for (let i = 0; i < this.n; i++) {
        const at = (from >> 2) + i * d + h * hw
        f.copyWithin(block + i * hw, at, at + hw)
      }
    }
  }
  private merge(to: number, from: number): void {
    const { heads, width: d } = this.m.c
    const hw = this.m.headWidth
    const f = this.m.k.f32
    for (let h = 0; h < heads; h++) {
      const block = (from >> 2) + h * this.longest * hw
      for (let i = 0; i < this.n; i++) f.copyWithin((to >> 2) + i * d + h * hw, block + i * hw, block + i * hw + hw)
    }
  }

  /** Log probability of the words at the `judged` places. Keeps everything needed to go backward. */
  score(ids: readonly number[], judged: readonly number[]): number {
    const { m, tmp } = this
    const { run, f32 } = m.k
    const { width: d, heads } = m.c
    const hw = m.headWidth
    const n = (this.n = ids.length - 1) // the last token is only a target
    const wide = round4(n)
    for (let i = 0; i < n; i++) f32.copyWithin((tmp.x >> 2) + i * d, (m.embed >> 2) + ids[i] * d, (m.embed >> 2) + (ids[i] + 1) * d)

    for (let l = 0; l < m.c.layers; l++) {
      const K = this.keep[l]
      m.k.view(K.x1, n * d).set(m.k.view(tmp.x, n * d))
      run.norm(K.h1, tmp.x, K.s1, n, d)
      this.through(l, 'q', tmp.gq, K.h1)
      this.through(l, 'k', tmp.gk, K.h1)
      this.through(l, 'v', tmp.gv, K.h1)
      for (let i = 0; i < n; i++) {
        m.rotate(tmp.gq + i * d * 4, i)
        m.rotate(tmp.gk + i * d * 4, i)
      }
      this.split(K.q, tmp.gq)
      this.split(K.k, tmp.gk)
      this.split(K.v, tmp.gv)
      for (let h = 0; h < heads; h++) {
        const off = h * this.longest * hw * 4
        const p = K.p + h * this.longest * this.longest * 4
        // rows are `wide` long; anything past the current token is set to zero (no peeking ahead)
        run.matmulT(p, K.q + off, K.k + off, n, hw, wide)
        for (let i = 0; i < n; i++) {
          run.softmax(p + i * wide * 4, i + 1, 1 / Math.sqrt(hw))
          f32.fill(0, (p >> 2) + i * wide + i + 1, (p >> 2) + (i + 1) * wide)
        }
        run.matmul(tmp.heads + off, p, K.v + off, n, wide, hw)
      }
      this.merge(K.y, tmp.heads)
      this.through(l, 'o', tmp.g, K.y)
      run.add(tmp.x, tmp.g, n * d)
      m.k.view(K.x2, n * d).set(m.k.view(tmp.x, n * d))
      run.norm(K.h2, tmp.x, K.s2, n, d)
      this.through(l, 'up', K.u, K.h2)
      run.reluSquared(K.a, K.u, n * 4 * d)
      this.through(l, 'down', tmp.g, K.a)
      run.add(tmp.x, tmp.g, n * d)
    }
    run.norm(tmp.f, tmp.x, tmp.sf, n, d)
    run.matmul(tmp.logits, tmp.f, m.head, n, d, m.vocabRow)

    let total = 0
    for (const place of judged) {
      const at = tmp.logits + (place - 1) * m.vocabRow * 4 // each word is predicted from the one before it
      const row = m.k.view(at, m.vocabRow)
      row.fill(-1e9, m.c.vocab)
      run.softmax(at, m.vocabRow, 1)
      total += Math.log(Math.max(row[ids[place]], 1e-30))
    }
    return total
  }

  /** Add `weight` times the gradient of the last score() to the running total. */
  backward(ids: readonly number[], judged: readonly number[], weight: number): void {
    const { m, tmp, n } = this
    const { run, f32 } = m.k
    const { width: d, heads } = m.c
    const hw = m.headWidth
    const wide = round4(n)

    const wanted = new Set(judged)
    for (let i = 0; i < n; i++) {
      const row = m.k.view(tmp.logits + i * m.vocabRow * 4, m.vocabRow)
      if (!wanted.has(i + 1)) {
        row.fill(0)
        continue
      }
      for (let j = 0; j < row.length; j++) row[j] *= -weight
      row[ids[i + 1]] += weight
    }
    run.matmulT(tmp.gh, tmp.logits, m.head, n, m.vocabRow, d)
    m.k.view(tmp.g, n * d).fill(0)
    this.backNorm(tmp.g, tmp.x, tmp.sf, tmp.gh)

    for (let l = m.c.layers - 1; l >= 0; l--) {
      const K = this.keep[l]
      // feed-forward
      this.back(l, 'down', tmp.gu, K.a, tmp.g, true)
      const gu = m.k.view(tmp.gu, n * 4 * d)
      const u = m.k.view(K.u, n * 4 * d)
      for (let i = 0; i < gu.length; i++) gu[i] *= u[i] > 0 ? 2 * u[i] : 0
      this.back(l, 'up', tmp.gh, K.h2, tmp.gu, true)
      this.backNorm(tmp.g, K.x2, K.s2, tmp.gh)

      // attention
      this.back(l, 'o', tmp.gy, K.y, tmp.g, true)
      this.split(tmp.heads, tmp.gy)
      for (let h = 0; h < heads; h++) {
        const off = h * this.longest * hw * 4
        const p = K.p + h * this.longest * this.longest * 4
        const gv = m.k.view(tmp.headsB + off, this.longest * hw)
        gv.fill(0)
        run.accumulate(tmp.headsB + off, p, tmp.heads + off, n, wide, hw) // gradient for the values
        run.matmulT(tmp.gp, tmp.heads + off, K.v + off, n, hw, wide)
        for (let i = 0; i < n; i++) {
          const a = (tmp.gp >> 2) + i * wide
          const b = (p >> 2) + i * wide
          let dot = 0
          for (let j = 0; j <= i; j++) dot += f32[a + j] * f32[b + j]
          for (let j = 0; j <= i; j++) f32[a + j] = (f32[b + j] * (f32[a + j] - dot)) / Math.sqrt(hw)
          f32.fill(0, a + i + 1, a + wide)
        }
        run.matmul(tmp.heads + off, tmp.gp, K.k + off, n, wide, hw) // for the queries
        const gk = m.k.view(tmp.headsC + off, this.longest * hw)
        gk.fill(0)
        run.accumulate(tmp.headsC + off, tmp.gp, K.q + off, n, wide, hw) // for the keys
      }
      this.merge(tmp.gq, tmp.heads)
      this.merge(tmp.gk, tmp.headsC)
      this.merge(tmp.gv, tmp.headsB)
      for (let i = 0; i < n; i++) {
        m.rotate(tmp.gq + i * d * 4, i, -1)
        m.rotate(tmp.gk + i * d * 4, i, -1)
      }
      this.back(l, 'q', tmp.gh, K.h1, tmp.gq, true)
      this.back(l, 'k', tmp.gh, K.h1, tmp.gk, false)
      this.back(l, 'v', tmp.gh, K.h1, tmp.gv, false)
      this.backNorm(tmp.g, K.x1, K.s1, tmp.gh)
    }
  }

  /** Fold an adapter into the model's own weights, starting from the untouched originals. */
  fold(original: Float32Array, lora: Float32Array | null): void {
    const { m } = this
    const { run } = m.k
    m.k.view(m.embed, original.length).set(original)
    if (!lora) return
    this.set(lora)
    for (const s of this.shapes) {
      run.addMatmul(m.layers[s.layer][s.part], this.lora + s.a * 4, this.lora + s.b * 4, s.inputs, RANK, s.outputs)
    }
  }
}

/** AdamW without weight decay, for the adapter. Runs on the main thread between gradient steps. */
export class Adam {
  private m: Float32Array
  private v: Float32Array
  private t = 0
  constructor(size: number, private readonly b1 = 0.9, private readonly b2 = 0.95, private readonly eps = 1e-8) {
    this.m = new Float32Array(size)
    this.v = new Float32Array(size)
  }
  step(x: Float32Array, g: Float32Array, lr: number): void {
    this.t++
    const c1 = 1 - this.b1 ** this.t
    const c2 = 1 - this.b2 ** this.t
    for (let i = 0; i < x.length; i++) {
      this.m[i] = this.b1 * this.m[i] + (1 - this.b1) * g[i]
      this.v[i] = this.b2 * this.v[i] + (1 - this.b2) * g[i] * g[i]
      x[i] -= (lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + this.eps)
    }
  }
}
