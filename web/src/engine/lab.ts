/**
 * The whole experiment, running in the visitor's browser: watch the agent fail, find each wrong
 * turn, learn from those moments, and test the result on incidents it has never seen.
 * The Python twin is src/wrongturn/rescue.py plus learn.py.
 */
import { Adam, loraShapes, newLora } from './learn'
import type { Config } from './model'
import type { Pool } from './pool'
import { Rng } from './rng'
import type { Move, Played } from './rollout'
import { Search } from './search'
import type { Lesson, Won } from './worker'
import { makeIncident, type Step, type World } from './world'

export interface Option extends Move {
  wins: number
  tries: number
}

/** Success rate, pulled a little toward one in three, so one lucky replay does not decide. */
export const rate = (o: Option) => (o.wins + 1) / (o.tries + 3)

/** A lesson needs a move that wins more often than not. */
export const GOOD_MOVE = 0.5

export interface Replay {
  step: number
  option: Option
  played: Played
}

/** One failed run and everything we learn about how it could have gone differently. */
export class Rescue {
  readonly search: Search
  readonly alert: string
  constructor(readonly seed: number, readonly world: World, readonly steps: readonly Step[], readonly options: Option[][]) {
    this.search = new Search(steps.length)
    this.alert = makeIncident(seed, world).alert
  }

  /** Pick another move for this step. Likely ones come up more often, unlikely ones get a real chance too. */
  draw(step: number, rng: Rng): Option {
    const options = this.options[step - 1]
    const w = options.map((o) => Math.sqrt(o.chance) + 1e-9)
    let left = rng.float() * w.reduce((a, b) => a + b, 0)
    return options[Math.max(0, w.findIndex((x) => (left -= x) <= 0))]
  }

  /** Thompson sampling: the move that looks best after one random draw from what we believe. */
  promising(step: number, rng: Rng): Option {
    const score = this.options[step - 1].map((o) => beta(1 + o.wins, 1 + o.tries - o.wins, rng))
    return this.options[step - 1][score.indexOf(Math.max(...score))]
  }

  best(step: number): Option {
    return [...this.options[step - 1]].sort((a, b) => rate(b) - rate(a) || b.chance - a.chance)[0]
  }
}

export interface Learned {
  lora: Float32Array
  losses: number[]
}

export class Lab {
  readonly rng: Rng
  replays = 0
  onReplays: ((won: boolean[]) => void) | null = null // lets the page show every single replay
  constructor(readonly pool: Pool, readonly config: Config, seed = 1) {
    this.rng = new Rng(seed)
  }

  /** Let the agent handle these incidents once each. */
  attempt(seeds: number[], world: World = 'tonight', temperature = 1): Promise<Played[]> {
    return this.pool.play(seeds.map((seed) => ({ seed, world, keep: [] })), this.rng.u32(), temperature)
  }

  async rescue(runs: { seed: number; world: World; steps: readonly Step[] }[]): Promise<Rescue[]> {
    const moves = await this.pool.moves(runs.map((r) => ({ alert: makeIncident(r.seed, r.world).alert, steps: r.steps })))
    return runs.map((r, i) => new Rescue(r.seed, r.world, r.steps, moves[i].map((step) => step.map((m) => ({ ...m, wins: 0, tries: 0 })))))
  }

  /** Rewind each run to its step, take the other move, and let the agent play on by itself. */
  async replay(tests: { rescue: Rescue; step: number; option: Option }[]): Promise<Replay[]> {
    const jobs = tests.map(({ rescue: r, step, option }) => ({ seed: r.seed, world: r.world, keep: r.steps.slice(0, step - 1), move: option.move }))
    const played = await this.pool.play(jobs, this.rng.u32())
    this.replays += tests.length
    this.onReplays?.(played.map((p) => p.success))
    return tests.map(({ step, option }, i) => {
      option.tries++
      if (played[i].success) option.wins++
      return { step, option, played: played[i] }
    })
  }

  /** One round of the search for a single run. The page calls this in a loop and shows every replay. */
  async look(rescue: Rescue, count: number): Promise<Replay[]> {
    const steps = rescue.search.nextBatch(count, () => this.rng.float())
    const done = await this.replay(steps.map((step) => ({ rescue, step, option: rescue.draw(step, this.rng) })))
    for (const r of done) rescue.search.record(r.step, r.played.success)
    return done
  }

  /** The same search for many runs side by side. */
  async findAll(rescues: Rescue[], budget = 64, sure = 0.95, batch = 4, onRound?: (open: number) => void): Promise<void> {
    let open = rescues
    while (open.length) {
      const tests = open.flatMap((rescue) =>
        rescue.search.nextBatch(Math.min(batch, budget - rescue.search.used), () => this.rng.float()).map((step) => ({ rescue, step, option: rescue.draw(step, this.rng) })))
      const done = await this.replay(tests)
      done.forEach((d, i) => tests[i].rescue.search.record(d.step, d.played.success))
      open = open.filter((r) => r.search.used < budget && r.search.answer().sure < sure)
      onRound?.(open.length)
    }
  }

  /** Which other move works best at the chosen step? Replays go to the moves that still look good. */
  async findBetter(tests: { rescue: Rescue; step: number }[], budget = 24, batch = 4, onRound?: (done: number) => void): Promise<Option[]> {
    for (let used = 0; used < budget; used += batch) {
      await this.replay(tests.flatMap((t) => Array.from({ length: batch }, () => ({ ...t, option: t.rescue.promising(t.step, this.rng) }))))
      onRound?.((used + batch) / budget)
    }
    return tests.map((t) => t.rescue.best(t.step))
  }

  /** Train a fresh adapter on the lessons, reread some won runs along the way, then switch every copy of the model to it. */
  async learn(lessons: Lesson[], won: Won[], { steps = 60, batch = 16, reread = 8, lr = 1e-3, beta: strength = 0.3, weight = 1 } = {}, onStep?: (s: { step: number; total: number; loss: number; lora: Float32Array }) => void): Promise<Learned> {
    if (!lessons.length) throw new Error('there is nothing to learn from')
    const { width, layers } = this.config
    const lora = newLora(width, layers, () => normal(this.rng))
    const adam = new Adam(loraShapes(width, layers).size)
    const before = await this.pool.gap(lessons) // what the untrained model prefers, and by how much
    const losses: number[] = []
    const nextLessons = this.shuffled(lessons.length)
    const nextWon = this.shuffled(won.length)
    for (let step = 1; step <= steps; step++) {
      const pick = nextLessons(batch)
      const again = nextWon(reread).map((i) => won[i])
      const g = await this.pool.gradient(lora, pick.map((i) => lessons[i]), pick.map((i) => before[i]), strength, again, weight)
      adam.step(lora, g.gradient, lr * (1 - losses.length / steps))
      losses.push(g.loss)
      onStep?.({ step, total: steps, loss: g.loss, lora })
    }
    await this.pool.use(lora)
    return { lora, losses }
  }

  /** Numbers below `count` in random order. Every one comes once before any comes again. */
  private shuffled(count: number): (n: number) => number[] {
    let order: number[] = []
    return (n) => {
      while (order.length < Math.min(n, count)) order = order.concat(this.rng.shuffle(Array.from({ length: count }, (_, i) => i)))
      return order.splice(0, n)
    }
  }
}

/** The moments worth learning from: a step that could still save the run, and a move there that usually works. */
export function lessonsFrom(rescues: Rescue[], better: (Option | null)[]): Lesson[] {
  return rescues.flatMap((r, i) => {
    const { step } = r.search.answer()
    const o = better[i]
    if (!step || !o || rate(o) <= GOOD_MOVE) return []
    return [{ alert: r.alert, steps: r.steps.slice(0, step - 1), better: o.move, worse: r.steps[step - 1][0] }]
  })
}

function normal(rng: Rng): number {
  return Math.sqrt(-2 * Math.log(1 - rng.float())) * Math.cos(2 * Math.PI * rng.float())
}

function gamma(shape: number, rng: Rng): number {
  // Marsaglia and Tsang, good for shapes of 1 and up, which is all we need
  const d = shape - 1 / 3
  const c = 1 / Math.sqrt(9 * d)
  for (;;) {
    const x = normal(rng)
    const v = (1 + c * x) ** 3
    if (v > 0 && Math.log(1 - rng.float()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v
  }
}

function beta(a: number, b: number, rng: Rng): number {
  const x = gamma(a, rng)
  return x / (x + gamma(b, rng))
}
