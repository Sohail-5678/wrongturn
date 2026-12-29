// The hot loops of the model, compiled to WebAssembly with SIMD (four numbers per instruction).
// This is AssemblyScript: TypeScript syntax, but `usize` values are raw memory addresses.
// Matrices are stored row by row as 32-bit floats. Row widths are always a multiple of 4.

// out[n×b] = x[n×a] · w[a×b]
export function matmul(out: usize, x: usize, w: usize, n: i32, a: i32, b: i32): void {
  memory.fill(out, 0, (<usize>(n * b)) << 2)
  addMatmul(out, x, w, n, a, b)
}

// out[n×b] += x[n×a] · w[a×b]
export function addMatmul(out: usize, x: usize, w: usize, n: i32, a: i32, b: i32): void {
  const row: usize = (<usize>b) << 2
  const four = a & ~3
  for (let i = 0; i < n; i++) {
    const o = out + <usize>i * row
    const xi = x + ((<usize>(i * a)) << 2)
    let k = 0
    for (; k < four; k += 4) {
      const p = xi + ((<usize>k) << 2)
      const x0 = load<f32>(p), x1 = load<f32>(p, 4), x2 = load<f32>(p, 8), x3 = load<f32>(p, 12)
      // The feed-forward layer switches many values off. Skipping them saves about half the work.
      if (x0 == 0 && x1 == 0 && x2 == 0 && x3 == 0) continue
      const v0 = f32x4.splat(x0), v1 = f32x4.splat(x1), v2 = f32x4.splat(x2), v3 = f32x4.splat(x3)
      const w0 = w + <usize>k * row, w1 = w0 + row, w2 = w1 + row, w3 = w2 + row
      for (let j: usize = 0; j < row; j += 16) {
        let s = v128.load(o + j)
        s = f32x4.add(s, f32x4.mul(v0, v128.load(w0 + j)))
        s = f32x4.add(s, f32x4.mul(v1, v128.load(w1 + j)))
        s = f32x4.add(s, f32x4.mul(v2, v128.load(w2 + j)))
        s = f32x4.add(s, f32x4.mul(v3, v128.load(w3 + j)))
        v128.store(o + j, s)
      }
    }
    for (; k < a; k++) {
      const v = f32x4.splat(load<f32>(xi + ((<usize>k) << 2)))
      const wk = w + <usize>k * row
      for (let j: usize = 0; j < row; j += 16) {
        v128.store(o + j, f32x4.add(v128.load(o + j), f32x4.mul(v, v128.load(wk + j))))
      }
    }
  }
}

// out[n×a] = y[n×b] · wᵀ   where w is a×b. Used for attention scores and for gradients.
export function matmulT(out: usize, y: usize, w: usize, n: i32, b: i32, a: i32): void {
  const row: usize = (<usize>b) << 2
  const four = a & ~3
  for (let i = 0; i < n; i++) {
    const yi = y + <usize>i * row
    let o = out + ((<usize>(i * a)) << 2)
    let k = 0
    for (; k < four; k += 4) {
      const w0 = w + <usize>k * row, w1 = w0 + row, w2 = w1 + row, w3 = w2 + row
      let s0 = f32x4.splat(0), s1 = s0, s2 = s0, s3 = s0
      for (let j: usize = 0; j < row; j += 16) {
        const v = v128.load(yi + j)
        s0 = f32x4.add(s0, f32x4.mul(v, v128.load(w0 + j)))
        s1 = f32x4.add(s1, f32x4.mul(v, v128.load(w1 + j)))
        s2 = f32x4.add(s2, f32x4.mul(v, v128.load(w2 + j)))
        s3 = f32x4.add(s3, f32x4.mul(v, v128.load(w3 + j)))
      }
      store<f32>(o, sum(s0)); store<f32>(o, sum(s1), 4)
      store<f32>(o, sum(s2), 8); store<f32>(o, sum(s3), 12)
      o += 16
    }
    for (; k < a; k++) {
      const wk = w + <usize>k * row
      let s = f32x4.splat(0)
      for (let j: usize = 0; j < row; j += 16) s = f32x4.add(s, f32x4.mul(v128.load(yi + j), v128.load(wk + j)))
      store<f32>(o, sum(s))
      o += 4
    }
  }
}

// out[a×b] += xᵀ[a×n] · y[n×b]. Gradients of a weight matrix are sums of this shape.
export function accumulate(out: usize, x: usize, y: usize, n: i32, a: i32, b: i32): void {
  const row: usize = (<usize>b) << 2
  for (let i = 0; i < n; i++) {
    const yi = y + <usize>i * row
    const xi = x + ((<usize>(i * a)) << 2)
    for (let k = 0; k < a; k++) {
      const f = load<f32>(xi + ((<usize>k) << 2))
      if (f == 0) continue
      const v = f32x4.splat(f)
      const o = out + <usize>k * row
      for (let j: usize = 0; j < row; j += 16) {
        v128.store(o + j, f32x4.add(v128.load(o + j), f32x4.mul(v, v128.load(yi + j))))
      }
    }
  }
}

// @ts-ignore: decorator
@inline function sum(v: v128): f32 {
  return f32x4.extract_lane(v, 0) + f32x4.extract_lane(v, 1) + f32x4.extract_lane(v, 2) + f32x4.extract_lane(v, 3)
}

// e^x for four numbers: split into a power of two and a small remainder, then a short polynomial.
// @ts-ignore: decorator
@inline function exp4(x: v128): v128 {
  x = f32x4.max(x, f32x4.splat(-87))
  const n = f32x4.nearest(f32x4.mul(x, f32x4.splat(1.44269504)))
  let r = f32x4.sub(x, f32x4.mul(n, f32x4.splat(0.693359375)))
  r = f32x4.sub(r, f32x4.mul(n, f32x4.splat(-2.12194440e-4)))
  let p = f32x4.splat(1.9875691500e-4)
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(1.3981999507e-3))
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(8.3334519073e-3))
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(4.1665795894e-2))
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(1.6666665459e-1))
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(5.0000001201e-1))
  p = f32x4.add(f32x4.mul(f32x4.mul(p, r), r), f32x4.add(r, f32x4.splat(1)))
  return f32x4.mul(p, i32x4.shl(i32x4.add(i32x4.trunc_sat_f32x4_s(n), i32x4.splat(127)), 23))
}

// Turn a row of scores into probabilities, in place. The row must have room up to a multiple of 4.
export function softmax(p: usize, len: i32, scale: f32): void {
  const end = p + ((<usize>len) << 2)
  for (let i = end; (i - p) & 15; i += 4) store<f32>(i, -Infinity) // pad the last group
  let top = f32x4.splat(-Infinity)
  for (let i = p; i < end; i += 16) top = f32x4.max(top, v128.load(i))
  const t = f32x4.splat(max(max(f32x4.extract_lane(top, 0), f32x4.extract_lane(top, 1)), max(f32x4.extract_lane(top, 2), f32x4.extract_lane(top, 3))))
  const s = f32x4.splat(scale)
  let total = f32x4.splat(0)
  for (let i = p; i < end; i += 16) {
    const e = exp4(f32x4.mul(f32x4.sub(v128.load(i), t), s))
    v128.store(i, e)
    total = f32x4.add(total, e)
  }
  const inv = f32x4.splat(1 / sum(total))
  for (let i = p; i < end; i += 16) v128.store(i, f32x4.mul(v128.load(i), inv))
}

// y = x scaled to unit average size, row by row (RMS norm). The scale of each row goes to `scales`.
export function norm(y: usize, x: usize, scales: usize, n: i32, d: i32): void {
  const row: usize = (<usize>d) << 2
  for (let i = 0; i < n; i++) {
    let s = f32x4.splat(0)
    for (let j: usize = 0; j < row; j += 16) { const v = v128.load(x + j); s = f32x4.add(s, f32x4.mul(v, v)) }
    const f: f32 = 1 / sqrt<f32>(sum(s) / <f32>d + 1e-6)
    store<f32>(scales + ((<usize>i) << 2), f)
    const g = f32x4.splat(f)
    for (let j: usize = 0; j < row; j += 16) v128.store(y + j, f32x4.mul(v128.load(x + j), g))
    x += row; y += row
  }
}

// y = max(x, 0)², the activation between the two feed-forward layers
export function reluSquared(y: usize, x: usize, count: i32): void {
  const zero = f32x4.splat(0)
  for (let j: usize = 0, end = (<usize>count) << 2; j < end; j += 16) {
    const v = f32x4.max(v128.load(x + j), zero)
    v128.store(y + j, f32x4.mul(v, v))
  }
}

// y += x
export function add(y: usize, x: usize, count: i32): void {
  for (let j: usize = 0, end = (<usize>count) << 2; j < end; j += 16) {
    v128.store(y + j, f32x4.add(v128.load(y + j), v128.load(x + j)))
  }
}
