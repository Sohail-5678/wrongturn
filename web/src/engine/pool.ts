/** Spreads work over several workers, so replays use every core of the visitor's machine. */
import { Engine, type Answers, type Homework, type Lesson, type Request, type Won } from './worker'
import { countWeights, type Config } from './model'
import type { Job, Move, Played } from './rollout'
import type { Vocabulary } from './tokenizer'
import type { Step } from './world'

interface Seat {
  ask<K extends Request['kind']>(r: Extract<Request, { kind: K }>): Promise<Answers[K]>
  close(): void
}

function workerSeat(make: () => Worker): Seat {
  const worker = make()
  const waiting = new Map<number, { resolve: (x: never) => void; reject: (e: Error) => void }>()
  let id = 0
  worker.onmessage = (e: MessageEvent<{ id: number; answer?: never; error?: string }>) => {
    const w = waiting.get(e.data.id)
    waiting.delete(e.data.id)
    if (e.data.error) w?.reject(new Error(e.data.error))
    else w?.resolve(e.data.answer as never)
  }
  worker.onerror = (e) => {
    for (const w of waiting.values()) w.reject(new Error(e.message || 'worker failed to start'))
    waiting.clear()
  }
  return {
    ask: (request) =>
      new Promise((resolve, reject) => {
        waiting.set(++id, { resolve: resolve as (x: never) => void, reject })
        worker.postMessage({ id, request })
      }),
    close: () => worker.terminate(),
  }
}

/** Fallback for places where workers are blocked: the same engine on the page, giving way between tasks. */
function pageSeat(): Seat {
  const engine = new Engine()
  return {
    ask: async (request) => {
      await new Promise((r) => setTimeout(r, 0))
      return engine.handle(request)
    },
    close: () => {},
  }
}

export class Pool {
  private constructor(private readonly seats: Seat[], readonly weights: number) {}

  static async open(makeWorker: (() => Worker) | null, config: Config, vocabulary: Vocabulary, file: ArrayBuffer, count: number): Promise<Pool> {
    const load = (s: Seat) => s.ask({ kind: 'load', config, vocabulary, file })
    const weights = countWeights(config)
    if (makeWorker) {
      const seats: Seat[] = []
      try {
        for (let i = 0; i < count; i++) seats.push(workerSeat(makeWorker))
        await Promise.race([Promise.all(seats.map(load)), new Promise((_, no) => setTimeout(() => no(new Error('workers took too long')), 15000))])
        return new Pool(seats, weights)
      } catch {
        seats.forEach((s) => s.close())
      }
    }
    const seat = pageSeat()
    await load(seat)
    return new Pool([seat], weights)
  }

  close(): void {
    this.seats.forEach((s) => s.close())
  }

  /** Play jobs, split evenly. Results come back in the order the jobs were given. */
  async play(jobs: Job[], seed: number, temperature = 1): Promise<Played[]> {
    const parts = this.deal(jobs)
    const done = await Promise.all(parts.map((p, i) => (p.length ? this.seats[i].ask({ kind: 'play', jobs: p, seed: (seed + i * 7919) >>> 0, temperature }) : null)))
    return this.gather(done.map((d) => d?.played ?? []), jobs.length)
  }

  /** For every step of every run: the most likely other moves. */
  async moves(runs: { alert: string; steps: readonly Step[] }[]): Promise<Move[][][]> {
    const parts = this.deal(runs)
    return this.gather(await Promise.all(parts.map((p, i) => (p.length ? this.seats[i].ask({ kind: 'moves', runs: p }) : []))), runs.length)
  }

  async gap(lessons: Lesson[]): Promise<number[]> {
    const parts = this.deal(lessons)
    return this.gather(await Promise.all(parts.map((p, i) => (p.length ? this.seats[i].ask({ kind: 'gap', lessons: p }) : []))), lessons.length)
  }

  /** The gradient for one batch, summed over all workers. */
  async gradient(lora: Float32Array, lessons: Lesson[], before: number[], beta: number, won: Won[], weight: number): Promise<Answers['gradient']> {
    const [a, b, c] = [this.deal(lessons), this.deal(before), this.deal(won).reverse()] // reversed, so nobody gets the extra one of both
    const shares = { beta, lessonShare: 1 / lessons.length, wonShare: weight / Math.max(1, won.length) }
    const work = a.map((_, i): Homework => ({ lessons: a[i], before: b[i], won: c[i], ...shares }))
    const parts = await Promise.all(work.map((w, i) => (w.lessons.length + w.won.length ? this.seats[i].ask({ kind: 'gradient', lora, work: w }) : null)))
    const gradient = new Float32Array(lora.length)
    let loss = 0
    for (const p of parts) {
      if (!p) continue
      loss += p.loss
      for (let i = 0; i < gradient.length; i++) gradient[i] += p.gradient[i]
    }
    return { gradient, loss }
  }

  async use(lora: Float32Array | null): Promise<void> {
    await Promise.all(this.seats.map((s) => s.ask({ kind: 'use', lora })))
  }

  private deal<T>(items: readonly T[]): T[][] {
    return this.seats.map((_, s) => items.filter((_, i) => i % this.seats.length === s))
  }

  private gather<T>(parts: T[][], count: number): T[] {
    return Array.from({ length: count }, (_, i) => parts[i % this.seats.length][Math.floor(i / this.seats.length)])
  }
}
