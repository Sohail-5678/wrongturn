/** Loads the SIMD module and hands out memory for it. One instance per worker. */
import wasm from './kernels.gen'

interface Exports {
  matmul(out: number, x: number, w: number, n: number, a: number, b: number): void
  addMatmul(out: number, x: number, w: number, n: number, a: number, b: number): void
  matmulT(out: number, y: number, w: number, n: number, b: number, a: number): void
  accumulate(out: number, x: number, y: number, n: number, a: number, b: number): void
  softmax(p: number, len: number, scale: number): void
  norm(y: number, x: number, scales: number, n: number, d: number): void
  reluSquared(y: number, x: number, count: number): void
  add(y: number, x: number, count: number): void
}

export class Kernels {
  readonly run: Exports
  readonly f32: Float32Array
  private top = 4096

  constructor(megabytes: number) {
    const memory = new WebAssembly.Memory({ initial: megabytes * 16 })
    const bytes = Uint8Array.from(atob(wasm), (c) => c.charCodeAt(0))
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {
      env: { memory, abort: () => { throw new Error('kernel stopped') } },
    })
    this.run = instance.exports as unknown as Exports
    this.f32 = new Float32Array(memory.buffer)
  }

  /** Reserve room for `floats` numbers. Returns the address in bytes, always a multiple of 16. */
  alloc(floats: number): number {
    const at = this.top
    this.top += Math.ceil(floats / 4) * 16
    if (this.top > this.f32.byteLength) throw new Error('model memory is full')
    return at
  }

  view(address: number, floats: number): Float32Array {
    return this.f32.subarray(address >> 2, (address >> 2) + floats)
  }
}
