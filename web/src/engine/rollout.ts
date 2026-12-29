/** Run many copies of the agent at once, all in lockstep: one token per copy per tick. */
import { ACT, ALERT, END, OBS, type Tokenizer } from './tokenizer'
import type { Model } from './model'
import { Rng } from './rng'
import { possibleMoves, prompt } from './transcript'
import { makeIncident, replay, type Outcome, type Run, type Step, type World } from './world'

export interface Job {
  seed: number
  world: World
  /** Steps to keep from an earlier run. The replay starts after them. */
  keep: readonly Step[]
  /** A forced next command: "what if it had done this instead?" */
  move?: string
}

export interface Played {
  steps: Step[]
  success: boolean
  outcome: Outcome
}

const MAX_COMMAND = 6

interface Lane {
  job: number
  slot: number
  run: Run
  steps: Step[]
  pending: number[] // tokens this copy still has to read
  words: number[] // the command it is writing
  at: number // how many tokens it has read
}

/**
 * Play every job to the end. Jobs that continue the same run share its history: it is read once,
 * then copied. `onStep` is called after each command, for the live view.
 */
export function play(model: Model, tok: Tokenizer, jobs: readonly Job[], seed: number, temperature = 1, onStep?: (job: number, step: Step) => void): Played[] {
  const rng = new Rng(seed)
  const out: Played[] = Array(jobs.length)
  const free = Array.from({ length: model.slotCount - 1 }, (_, i) => i)
  const spare = model.slotCount - 1 // holds the shared history
  let history: number[] = []
  // longest history first, so the shorter ones find theirs already read
  const queue = jobs.map((_, i) => i).sort((a, b) => jobs[a].seed - jobs[b].seed || jobs[b].keep.length - jobs[a].keep.length)
  const lanes: Lane[] = []

  const start = (i: number): void => {
    const job = jobs[i]
    const inc = makeIncident(job.seed, job.world)
    const run = replay(inc, job.keep.map((s) => s[0]))
    const steps = [...job.keep]
    const ids = prompt(tok, inc.alert, job.keep)
    if (job.move !== undefined && !run.outcome) {
      const reply = run.act(job.move)
      steps.push([job.move, reply])
      ids.push(...tok.encode(job.move), OBS, ...tok.encode(reply), ACT)
      onStep?.(i, steps[steps.length - 1])
    }
    if (run.outcome) {
      out[i] = { steps, success: run.success, outcome: run.outcome }
      return
    }
    let shared = 0
    while (shared < history.length && shared < ids.length - 1 && history[shared] === ids[shared]) shared++
    const needed = Math.min(ids.length - 1, prompt(tok, inc.alert, job.keep).length)
    if (shared < needed) {
      for (let p = shared; p < needed; p++) model.step([spare], [ids[p]], [p]) // new history: read it once
      history = ids.slice(0, needed)
      shared = needed
    }
    const slot = free.pop()!
    model.fork(spare, slot, shared)
    lanes.push({ job: i, slot, run, steps, pending: ids.slice(shared), words: [], at: shared })
  }

  while (queue.length || lanes.length) {
    while (queue.length && free.length) start(queue.shift()!)
    if (!lanes.length) continue
    const tokens = lanes.map((l) => l.pending.shift()!)
    const logits = model.step(lanes.map((l) => l.slot), tokens, lanes.map((l) => l.at))
    for (let i = lanes.length - 1; i >= 0; i--) {
      const lane = lanes[i]
      lane.at++
      if (lane.pending.length) continue
      const t = sample(logits.subarray(i * model.vocabRow, i * model.vocabRow + model.c.vocab), temperature, rng)
      if (t !== OBS && t !== END && lane.words.length < MAX_COMMAND) {
        lane.words.push(t)
        lane.pending.push(t)
        continue
      }
      const command = tok.decode(lane.words)
      const reply = lane.run.act(command)
      lane.steps.push([command, reply])
      lane.words = []
      onStep?.(lane.job, lane.steps[lane.steps.length - 1])
      if (lane.run.outcome) {
        out[lane.job] = { steps: lane.steps, success: lane.run.success, outcome: lane.run.outcome }
        free.push(lane.slot)
        lanes.splice(i, 1)
      } else lane.pending = [OBS, ...tok.encode(reply), ACT]
    }
  }
  return out
}

function sample(scores: Float32Array, temperature: number, rng: Rng): number {
  let best = 0
  for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i
  if (temperature <= 0) return best
  let total = 0
  const top = scores[best]
  for (let i = 0; i < scores.length; i++) total += Math.exp((scores[i] - top) / temperature)
  let left = rng.float() * total
  for (let i = 0; i < scores.length; i++) {
    left -= Math.exp((scores[i] - top) / temperature)
    if (left <= 0) return i
  }
  return best
}

export interface Move {
  move: string
  chance: number
}

/**
 * What else could the agent have done at each step? For every step of a run, the most likely other
 * moves with their exact probabilities, straight from the model. The run itself is read only once.
 */
export function otherMoves(model: Model, tok: Tokenizer, alert: string, steps: readonly Step[], count = 6): Move[][] {
  const reader = model.slotCount - 2
  let at = 0
  let after = new Float32Array(0)
  const read = (ids: number[]) => ids.forEach((t) => (after = model.step([reader], [t], [at++]) as Float32Array<ArrayBuffer>))
  read([ALERT, ...tok.encode(alert), ACT])
  return steps.map(([command, reply], i) => {
    const moves = possibleMoves(alert, steps.slice(0, i)).filter((m) => m !== command)
    const chances = moveChances(model, tok, reader, at, after, moves)
    const ranked = moves.map((move, j) => ({ move, chance: chances[j] })).sort((x, y) => y.chance - x.chance)
    read([...tok.encode(command), OBS, ...tok.encode(reply), ACT])
    return ranked.slice(0, count)
  })
}

/** Exact probability of each move, given a slot that has read `length` tokens and the scores that followed. */
export function moveChances(model: Model, tok: Tokenizer, slot: number, length: number, scores: Float32Array, moves: readonly string[]): number[] {
  const { vocab } = model.c
  const work = model.slotCount - 3
  model.fork(slot, work, length)
  const memo = new Map([['', logSoftmax(scores, vocab)]]) // moves that start with the same word share this work
  return moves.map((move) => {
    const ids = [...tok.encode(move), OBS]
    return Math.exp(
      ids.reduce((logp, id, i) => {
        const key = ids.slice(0, i).join()
        if (!memo.has(key)) {
          let out = scores
          for (let j = 0; j < i; j++) out = model.step([work], [ids[j]], [length + j])
          memo.set(key, logSoftmax(out, vocab))
        }
        return logp + memo.get(key)![id]
      }, 0),
    )
  })
}

function logSoftmax(scores: Float32Array, n: number): Float32Array {
  let top = -Infinity
  for (let i = 0; i < n; i++) top = Math.max(top, scores[i])
  let total = 0
  for (let i = 0; i < n; i++) total += Math.exp(scores[i] - top)
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) out[i] = scores[i] - top - Math.log(total)
  return out
}
