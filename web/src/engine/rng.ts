/** Same random numbers as src/wrongturn/rng.py, so a seed builds the same incident everywhere. */
export class Rng {
  private s: number
  constructor(seed: number) {
    this.s = seed >>> 0
  }
  u32(): number {
    this.s = (this.s + 0x6d2b79f5) >>> 0
    let t = this.s
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0
    t = (t ^ (t + Math.imul(t ^ (t >>> 7), t | 61))) >>> 0
    return (t ^ (t >>> 14)) >>> 0
  }
  below(n: number): number {
    return this.u32() % n
  }
  chance(percent: number): boolean {
    return this.below(100) < percent
  }
  /** A whole number from lo to hi, both included. */
  between(lo: number, hi: number): number {
    return lo + this.below(hi - lo + 1)
  }
  pick<T>(items: readonly T[]): T {
    return items[this.below(items.length)]
  }
  shuffle<T>(items: T[]): T[] {
    for (let i = items.length - 1; i > 0; i--) {
      const j = this.below(i + 1)
      ;[items[i], items[j]] = [items[j], items[i]]
    }
    return items
  }
  /** A number from 0 up to 1. */
  float(): number {
    return this.u32() / 4294967296
  }
}
