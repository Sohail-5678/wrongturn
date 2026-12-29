/**
 * Every fixed point is one incident the model has never seen. Lost ones lie on the ground like
 * embers, saved ones are up in the sky. After learning, each is played again and may rise.
 * Every spark is one replay: saved ones fly up, lost ones fall back.
 */
import { Rng } from '../engine/rng'
import { EMBER, Glow, ICE } from './glow'

interface Star {
  x: number
  high: number // where it sits when saved, 0 to 1
  low: number
  size: number
  won: boolean | null
  up: number // 0 on the ground, 1 in the sky
  from: number
  born: number
}
interface Spark {
  x: number
  drift: number
  high: number
  won: boolean
  born: number
}

const SPARK = 1500 // how long one spark lives, in ms
const MOST = 1400 // on a slow machine more than this would stutter

export class Sky {
  private readonly glow: Glow
  private readonly stars: Star[]
  private sparks: Spark[] = []
  private readonly rng = new Rng(7)
  private frame = 0
  private awake = 0
  private visible = true
  private readonly watch: IntersectionObserver
  private readonly calm = matchMedia('(prefers-reduced-motion: reduce)').matches

  constructor(canvas: HTMLCanvasElement, count: number) {
    this.glow = new Glow(canvas)
    const r = this.rng
    this.stars = Array.from({ length: count }, (_, i) => ({
      x: (i + 0.5 + (r.float() - 0.5) * 0.9) / count, high: r.float() ** 0.8, low: r.float() ** 2, size: 1.1 + 1.6 * r.float() ** 3, won: null, up: 0.5, from: 0.5, born: 0,
    }))
    // neighbours should not be tested one after the other, so mix the columns
    const xs = r.shuffle(this.stars.map((s) => s.x))
    this.stars.forEach((s, i) => (s.x = xs[i]))
    this.watch = new IntersectionObserver(([e]) => {
      this.visible = e.isIntersecting
      this.wake()
    })
    this.watch.observe(canvas)
    canvas.addEventListener('webglcontextrestored', this.wake)
    addEventListener('resize', this.wake)
  }

  close(): void {
    cancelAnimationFrame(this.frame)
    this.watch.disconnect()
    removeEventListener('resize', this.wake)
  }

  /** Keep drawing for a while. When nothing moves, nothing is drawn. */
  wake = (): void => {
    this.awake = performance.now() + 4800
    if (!this.frame && this.visible) this.frame = requestAnimationFrame(this.tick)
  }

  /** Show the result of each incident, one after the other. */
  show(won: boolean[], seconds = 2.4): void {
    const now = performance.now()
    this.stars.forEach((s, i) => {
      if (s.won === won[i]) return
      s.from = s.up
      s.won = won[i]
      s.born = now + (this.calm ? -9999 : (i / this.stars.length) * seconds * 1000)
    })
    this.wake()
  }

  /** One spark per replay, spread over the time until the next batch is expected. */
  replays(won: boolean[], seconds: number): void {
    if (this.calm) return
    const now = performance.now()
    const r = this.rng
    for (const w of won) {
      if (this.sparks.length >= MOST) break
      this.sparks.push({ x: r.float(), drift: (r.float() - 0.5) * 90, high: r.float(), won: w, born: now + r.float() * seconds * 1000 })
    }
    this.wake()
  }

  private tick = (now: number): void => {
    this.frame = 0
    const { glow } = this
    glow.begin()
    const { width: w, height: h } = glow
    const ground = h * 0.93
    const heat = this.stars.reduce((n, s) => n + (s.won === false ? 1 - s.up : 0), 0) / this.stars.length
    for (let i = 0; i < 14; i++) glow.dot(((i + 0.5) / 14) * w, h * 1.02, h * 0.17, EMBER, heat * 0.34)
    glow.line(0, ground + 8, w, ground + 8, 0.7, EMBER, 0.3)
    this.sparks = this.sparks.filter((s) => now - s.born < SPARK)
    for (const s of this.sparks) this.drawSpark(s, (now - s.born) / SPARK, w, h, ground)
    for (const s of this.stars) this.drawStar(s, now, w, h, ground)
    glow.end()
    if (this.visible && now < this.awake) this.frame = requestAnimationFrame(this.tick)
  }

  private drawSpark(s: Spark, t: number, w: number, h: number, ground: number): void {
    if (t < 0) return
    const at = (u: number): [number, number] => {
      const v = Math.max(0, u)
      const x = 16 + s.x * (w - 32) + s.drift * v
      if (s.won) return [x, ground - (0.25 + 0.6 * s.high) * h * (1 - (1 - v) ** 2.4)]
      return [x, ground - (0.05 + 0.17 * s.high) * h * 4 * v * (1 - v)]
    }
    const colour = s.won ? ICE : EMBER
    const light = (s.won ? 1 : 0.8) * Math.min(1, t * 12) * (1 - t) ** 1.4
    let [px, py] = at(t - 0.09)
    for (let i = 1; i <= 4; i++) {
      const [x, y] = at(t - 0.09 + (0.09 * i) / 4)
      this.glow.line(px, py, x, y, 1, colour, light * (i / 4) ** 1.6)
      ;[px, py] = [x, y]
    }
    this.glow.dot(px, py, 2, colour, light)
  }

  private drawStar(s: Star, now: number, w: number, h: number, ground: number): void {
    const { glow } = this
    const t = Math.min(1, Math.max(0, (now - s.born) / 1500))
    const goal = s.won === null ? 0.5 : s.won ? 1 : 0
    const e = goal > s.from ? 1 - (1 - t) ** 4 : t ** 2.2
    s.up = s.from + (goal - s.from) * e
    const x = 16 + s.x * (w - 32)
    const place = (up: number) => {
      const top = h * 0.07 + s.high * h * 0.6
      const bottom = ground - s.low * h * 0.1
      return bottom + (top - bottom) * up
    }
    const y = place(s.up)
    const fresh = t < 1 && s.won !== null
    if (fresh && s.won) {
      const back = Math.max(0, t - 0.12)
      glow.line(x, place(s.from + (1 - s.from) * (1 - (1 - back) ** 4)), x, y, s.size * 0.7, ICE, 0.8 * (1 - t))
    }
    if (s.won === null) glow.dot(x, y, s.size, ICE, 0.22)
    else glow.dot(x, y, s.size * (fresh ? 1.7 : 1), s.up > 0.5 ? ICE : EMBER, (s.up > 0.5 ? 0.85 : 0.6) + (fresh ? 0.8 : 0))
  }
}
