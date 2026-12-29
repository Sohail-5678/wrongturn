/**
 * The main picture. Left to right is the run, step by step. Height is the chance that the run
 * can still be saved. Every replay flies out from the step it was rewound to: saved ones rise,
 * lost ones sink and curl up, the way particles do in a cloud chamber when they run out of energy.
 */
import { Rng } from '../engine/rng'
import type { Config } from '../engine/model'
import { Cloud } from './cloud'
import { BONE, EMBER, Glow, ICE, type Colour } from './glow'

export const COLUMNS = 10

interface Spring {
  at: number
  goal: number
  speed: number
}
interface Track {
  from: number
  end: number
  won: boolean
  seed: number
  born: number
  points: Float32Array | null
  root: number // height of its step when it took off
}

const POINTS = 60
const spring = (at: number): Spring => ({ at, goal: at, speed: 0 })

export class Scene {
  readonly glow: Glow
  private cloud: Cloud | null = null
  private height = Array.from({ length: COLUMNS + 2 }, () => spring(0.5)) // 0 is the start, last is the end
  private belief = Array.from({ length: COLUMNS + 1 }, () => spring(0))
  private tracks: Track[] = []
  private steps = 0
  private drawn = 0 // how much of the path is visible, in steps
  private lostFrom = Infinity // the path is red after this step
  private route: { from: number; end: number; won: boolean; born: number } | null = null
  private shown = 0
  private arrived = 0
  private foldStart = 0
  private last = 0
  private awake = 0
  private frame = 0
  private visible = true
  private readonly watch: IntersectionObserver
  private readonly calm = matchMedia('(prefers-reduced-motion: reduce)').matches

  /** onMove receives the position of every step, so the page can keep its buttons on the line. */
  constructor(canvas: HTMLCanvasElement, private readonly onMove: (x: number[], y: number[]) => void) {
    this.glow = new Glow(canvas)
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

  /** Keep drawing for a while. When nothing moves, nothing is drawn, which spares the battery. */
  wake = (): void => {
    this.awake = performance.now() + 2600
    if (!this.frame && this.visible) this.frame = requestAnimationFrame(this.tick)
  }

  // ---- loading -------------------------------------------------------------------------------

  /** The loading picture. It needs WebGL. Without it, only the number of weights counts up. */
  openCloud(c: Config): Cloud | null {
    if (!this.glow.gl) return null
    this.cloud = new Cloud(this.glow.gl, c)
    if (innerWidth < 700) this.cloud.skip = 2
    this.wake()
    return this.cloud
  }

  /** How many weights have arrived. The picture follows at a steady speed, never ahead of the download. */
  arrive(weights: number): void {
    this.arrived = weights
    this.wake()
  }

  /** How many the picture shows. Nothing is drawn while it is scrolled away, and then nobody has to wait for it. */
  get shownWeights(): number {
    return this.glow.gl && this.visible ? Math.min(this.shown, this.arrived) : this.arrived
  }

  /** The network falls into the line. Resolves when it is done. */
  fold(): Promise<void> {
    this.foldStart = performance.now()
    this.wake()
    return new Promise((done) => setTimeout(done, this.calm || !this.cloud ? 50 : 1500))
  }

  // ---- the run -------------------------------------------------------------------------------

  clear(): void {
    this.tracks = []
    this.steps = this.drawn = 0
    this.lostFrom = Infinity
    this.route = null
    this.height.forEach((h) => (h.goal = 0.5))
    this.belief.forEach((b) => (b.goal = 0))
    this.wake()
  }

  setSteps(count: number): void {
    this.steps = count
    this.wake()
  }

  /** The run is over: its last stretch goes to the top or the bottom. */
  finish(won: boolean): void {
    this.height[COLUMNS + 1].goal = won ? 1 : 0
    if (!won) this.lostFrom = this.steps
    this.wake()
  }

  setHeights(chances: number[], belief: number[]): void {
    chances.forEach((c, i) => (this.height[i + 1].goal = c))
    belief.forEach((b, i) => (this.belief[i].goal = b))
    this.wake()
  }

  markLost(step: number): void {
    this.lostFrom = step
    this.wake()
  }

  /** `end` is the last step of the replay. */
  fly(from: number, end: number, won: boolean, seed: number, delay = 0): void {
    this.tracks.push({ from, end, won, seed, born: performance.now() + (this.calm ? -9999 : delay), points: null, root: 0 })
    this.wake()
  }

  /** What happened after another move: a bright path from the wrong turn to the top or to the bottom. */
  reroute(from: number, end: number, won: boolean): void {
    this.route = { from, end, won, born: performance.now() }
    this.tracks.forEach((t) => (t.born -= 60_000)) // let the old replays fade
    this.wake()
  }

  // ---- drawing -------------------------------------------------------------------------------

  private x(step: number): number {
    const w = this.glow.width
    const side = Math.max(16, w * 0.05)
    return side + ((w - 2 * side) * (step - 0.5)) / COLUMNS
  }
  private y(chance: number): number {
    const h = this.glow.height
    return h * 0.9 - chance * h * 0.76
  }

  private tick = (now: number): void => {
    this.frame = 0
    const dt = Math.min(0.05, (now - this.last) / 1000 || 0.016)
    this.last = now
    const { glow } = this
    const before = glow.width * 10_000 + glow.height
    glow.begin()
    const { width: w } = glow
    if (!w) return this.wake()
    if (w * 10_000 + glow.height !== before) for (const t of this.tracks) t.points = null

    if (this.cloud) this.drawCloud(now, dt)
    for (const s of [...this.height, ...this.belief]) {
      if (this.calm) s.at = s.goal
      s.speed += ((s.goal - s.at) * 90 - s.speed * 17) * dt
      s.at += s.speed * dt
    }
    this.drawn += (this.steps - this.drawn) * Math.min(1, dt * 9)

    const folded = this.cloud ? this.foldStart > 0 && now - this.foldStart > 900 : true
    if (folded) {
      const dim = this.cloud ? Math.min(1, (now - this.foldStart - 900) / 500) : 1
      glow.line(0, this.y(1), w, this.y(1), 0.7, ICE, 0.13 * dim)
      glow.line(0, this.y(0), w, this.y(0), 0.7, EMBER, 0.2 * dim)
      this.drawBeams()
      for (const t of this.tracks) this.drawTrack(t, now)
      this.drawRun(now, dim)
    }
    glow.end()
    this.onMove(
      Array.from({ length: COLUMNS }, (_, i) => this.x(i + 1)),
      this.height.slice(1, COLUMNS + 1).map((s) => this.y(s.at)),
    )
    if (this.visible && (now < this.awake || (this.cloud && !this.foldStart))) this.frame = requestAnimationFrame(this.tick)
  }

  private drawCloud(now: number, dt: number): void {
    const cloud = this.cloud!
    this.shown = Math.min(this.arrived, this.shown + (cloud.total * dt) / (this.calm ? 0.01 : 2.3))
    const fold = this.foldStart ? (now - this.foldStart) / 1500 : 0
    if (fold >= 1) {
      this.cloud = null
      return
    }
    if (dt > 0.034 && cloud.skip < 8 && !this.foldStart) cloud.skip++ // slow machine: draw fewer points
    const e = fold < 0.5 ? 4 * fold ** 3 : 1 - (-2 * fold + 2) ** 3 / 2
    cloud.draw(this.glow.width, this.glow.height, this.calm ? 1 : now / 1000, this.shown, e, [0, this.glow.width, this.y(0.5)])
  }

  /** One column of light per step: how strongly we believe that this step lost the run. */
  private drawBeams(): void {
    const half = (this.x(2) - this.x(1)) * 0.2
    this.belief.forEach((b, step) => {
      if (step && b.at > 0.01) this.glow.line(this.x(step), this.y(0) + 2, this.x(step), this.y(1.02), half, EMBER, b.at * 0.34)
    })
  }

  /** A smooth curve through the heights of all steps, without overshooting. */
  private along(from: number, to: number, paint: (x0: number, y0: number, x1: number, y1: number, at: number) => void): void {
    const n = 14
    const height = (s: number) => this.height[s > this.steps ? COLUMNS + 1 : s].at
    let [px, py] = [0, 0]
    for (let i = 0; i <= (to - from) * n; i++) {
      const s = from + i / n
      const a = Math.min(Math.floor(s), Math.ceil(to) - 1)
      const u = s - a
      const x = this.x(a) + (this.x(a + 1) - this.x(a)) * u
      const y = this.y(height(a) + (height(a + 1) - height(a)) * u * u * (3 - 2 * u))
      if (i) paint(px, py, x, y, s)
      ;[px, py] = [x, y]
    }
  }

  private drawRun(now: number, dim: number): void {
    if (!this.steps) {
      this.glow.line(0, this.y(0.5), this.glow.width, this.y(0.5), 0.8, BONE, 0.3 * dim)
      return
    }
    const over = this.height[COLUMNS + 1].goal !== 0.5
    const faded = this.route ? Math.max(0.16, 1 - (now - this.route.born) / 500) : 1
    this.glow.line(0, this.y(this.height[0].at), this.x(0), this.y(this.height[0].at), 1.5, BONE, 0.9)
    this.along(0, over ? this.steps + 0.85 : Math.max(0.05, this.drawn), (x0, y0, x1, y1, at) => {
      const lost = at > this.lostFrom
      this.glow.line(x0, y0, x1, y1, lost ? 1.5 : 1.6, lost ? EMBER : BONE, (lost ? 0.95 : 0.9) * (at > (this.route?.from ?? Infinity) ? faded : 1))
    })
    if (this.route) {
      const { from, end, won, born } = this.route
      const colour: Colour = won ? ICE : EMBER
      const go = this.calm ? 1 : Math.min(1, (now - born) / 1500)
      const e = 1 - (1 - go) ** 3
      const [x0, y0, x1] = [this.x(from), this.y(this.height[from].at), this.x(end) + (this.x(2) - this.x(1)) * 0.7]
      let [px, py] = [x0, y0]
      for (let i = 1; i <= 90 * e; i++) {
        const u = i / 90
        const x = x0 + (x1 - x0) * u
        const y = y0 + (this.y(won ? 1 : 0) - y0) * (1 - (1 - Math.min(1, u * 1.25)) ** 3)
        this.glow.line(px, py, x, y, 1.9, colour, 1.1 + 2.2 * Math.exp(-(90 * e - i) * 0.14) * (go < 1 ? 1 : 0))
        ;[px, py] = [x, y]
      }
      this.glow.dot(px, py, 5, colour, 1.2)
    }
  }

  private drawTrack(t: Track, now: number): void {
    const age = (now - t.born) / 1000
    if (age < 0) return
    t.points ??= this.shape(t)
    const n = t.points.length / 2 - 1
    const life = 0.5 + 0.11 * (t.end - t.from) + (t.won ? 0 : 0.35)
    const head = Math.min(1, age / life) * n
    const colour: Colour = t.won ? ICE : EMBER
    const cool = Math.max(0, age - life)
    const rest = t.won ? 0.13 + 0.25 * Math.exp(-cool * 1.6) : 0.07 + 0.22 * Math.exp(-cool * 2.2)
    const gone = age > 40 ? Math.max(0.25, 1 - (age - 60) / 0.8) : 1
    const p = t.points
    const moved = this.y(this.height[t.from].at) - t.root // the step has moved since: stay attached to it
    const y = (i: number) => p[2 * i + 1] + moved * Math.max(0, 1 - i / 34) ** 2
    const coil = Math.exp(-cool * 1.8) // the coil at the end fades away and leaves one ember
    for (let i = 0; i < head; i++) {
      const hot = age < life ? 1.5 * Math.exp((i - head) * 0.16) : 0
      const seen = (rest + hot) * gone * (i < POINTS ? 1 : coil)
      if (seen > 0.004) this.glow.line(p[2 * i], y(i), p[2 * i + 2], y(i + 1), t.won ? 1.15 : 1, colour, seen)
    }
    if (age < life) {
      const i = Math.min(n, Math.ceil(head))
      this.glow.dot(p[2 * i], y(i), 3.2, colour, 1.3)
    } else if (!t.won) this.glow.dot(p[2 * n], p[2 * n + 1], 1.8, EMBER, (0.3 + 0.7 * Math.exp(-cool * 2)) * gone)
  }

  /** The curve of one replay. It starts on the line, so it is worked out only when the replay takes off. */
  private shape(t: Track): Float32Array {
    const r = new Rng(t.seed)
    const wide = this.x(2) - this.x(1)
    const [x0, y0] = [this.x(t.from), (t.root = this.y(this.height[t.from].at))]
    const x1 = this.x(t.end) + wide * (t.won ? 0.15 + 0.5 * r.float() : 0.06 + 0.62 * r.float())
    const goal = t.won ? this.y(1) - 10 + 22 * r.float() : this.y(0) - 3 - 38 * r.float() ** 1.6
    const bend = 0.7 + 1.5 * r.float()
    const sway = (r.float() - 0.5) * 46
    const out: number[] = []
    for (let i = 0; i <= POINTS; i++) {
      const u = i / POINTS
      const e = u ** bend * (3 - 2 * u ** bend) * u ** 0.2
      out.push(x0 + (x1 - x0) * u, y0 + (goal - y0) * Math.min(1, e) + Math.sin(u * Math.PI) * sway)
    }
    if (!t.won) {
      // out of energy: the track winds up on itself
      const size = Math.min(wide * 0.22, 8 + 14 * r.float())
      const turns = 1.6 + 1.2 * r.float()
      for (let i = 1; i <= 46; i++) {
        const u = i / 46
        const radius = size * (1 - u) ** 0.7
        const a = Math.PI / 2 - u * turns * 2 * Math.PI
        out.push(x1 + Math.cos(a) * radius, goal - size + Math.sin(a) * radius + (size - radius) * 0.2)
      }
    }
    return Float32Array.from(out)
  }
}
