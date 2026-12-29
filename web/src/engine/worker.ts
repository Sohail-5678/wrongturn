/** One worker: its own copy of the model. It plays jobs, scores moves and computes gradients on request. */
import { Trainer } from './learn'
import { Model, unpack, type Config } from './model'
import { otherMoves, play, type Job, type Move, type Played } from './rollout'
import { OBS, Tokenizer, type Vocabulary } from './tokenizer'
import { prompt, wholeRun } from './transcript'
import type { Step } from './world'

export interface Lesson {
  alert: string
  steps: readonly Step[]
  better: string
  worse: string
}

/** A run that went well. Rereading a few of them keeps the model good at everything the lessons do not mention. */
export interface Won {
  alert: string
  steps: readonly Step[]
}

/** One worker's part of a training step. The two shares say how much one lesson and one won run count. */
export interface Homework {
  lessons: Lesson[]
  before: number[]
  won: Won[]
  beta: number
  lessonShare: number
  wonShare: number
}

export type Request =
  | { kind: 'load'; config: Config; vocabulary: Vocabulary; file: ArrayBuffer }
  | { kind: 'play'; jobs: Job[]; seed: number; temperature: number }
  | { kind: 'moves'; runs: { alert: string; steps: readonly Step[] }[] }
  | { kind: 'gap'; lessons: Lesson[] }
  | { kind: 'gradient'; lora: Float32Array; work: Homework }
  | { kind: 'use'; lora: Float32Array | null }

export interface Answers {
  load: true
  play: { played: Played[]; ms: number }
  moves: Move[][][]
  gap: number[]
  gradient: { gradient: Float32Array; loss: number }
  use: true
}

/** The same code runs inside a worker or, if workers are not available, on the page itself. */
export class Engine {
  private model!: Model
  private trainer!: Trainer
  private tok!: Tokenizer
  private original!: Float32Array

  handle<K extends Request['kind']>(r: Extract<Request, { kind: K }>): Answers[K]
  handle(r: Request): Answers[Request['kind']] {
    switch (r.kind) {
      case 'load': {
        const c = r.config
        this.original = unpack(c, r.file)
        this.model = new Model(c, this.original, 18, Trainer.megabytes(c.width, c.layers, c.heads, c.context, c.vocab))
        this.trainer = new Trainer(this.model, c.context)
        this.tok = new Tokenizer(r.vocabulary)
        return true
      }
      case 'play': {
        const start = performance.now()
        const played = play(this.model, this.tok, r.jobs, r.seed, r.temperature)
        return { played, ms: performance.now() - start }
      }
      case 'moves':
        return r.runs.map((x) => otherMoves(this.model, this.tok, x.alert, x.steps))
      case 'gap': {
        this.trainer.set(new Float32Array(this.trainer.size))
        return r.lessons.map((x) => {
          const { good, bad } = this.pair(x)
          return this.trainer.score(good.ids, good.own) - this.trainer.score(bad.ids, bad.own)
        })
      }
      case 'gradient': {
        const { trainer } = this
        const { lessons, before, won, beta, lessonShare, wonShare } = r.work
        trainer.set(r.lora)
        trainer.clear()
        let loss = 0
        lessons.forEach((x, i) => {
          const { good, bad } = this.pair(x)
          const a = trainer.score(good.ids, good.own)
          const gap = a - trainer.score(bad.ids, bad.own) - before[i]
          loss += lessonShare * Math.log1p(Math.exp(-beta * gap))
          const pull = (lessonShare * beta) / (1 + Math.exp(beta * gap)) // how strongly this lesson still pulls
          trainer.backward(bad.ids, bad.own, pull)
          trainer.score(good.ids, good.own)
          trainer.backward(good.ids, good.own, -pull)
        })
        for (const x of won) {
          const { ids, own } = wholeRun(this.tok, x.alert, x.steps)
          trainer.score(ids, own)
          trainer.backward(ids, own, -wonShare / own.length) // per word, so long runs do not count more
        }
        return { gradient: trainer.gradient(), loss }
      }
      case 'use':
        this.trainer.fold(this.original, r.lora)
        return true
    }
  }

  private pair(x: Lesson) {
    const head = prompt(this.tok, x.alert, x.steps)
    const end = (move: string) => {
      const words = [...this.tok.encode(move), OBS]
      return { ids: [...head, ...words], own: words.map((_, i) => head.length + i) }
    }
    return { good: end(x.better), bad: end(x.worse) }
  }
}

// Only when loaded as a worker: answer messages one by one.
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  const engine = new Engine()
  self.onmessage = (e: MessageEvent<{ id: number; request: Request }>) => {
    const { id, request } = e.data
    try {
      self.postMessage({ id, answer: engine.handle(request) })
    } catch (error) {
      self.postMessage({ id, error: String(error) })
    }
  }
}
