/** The browser must behave exactly like the Python code that trained and measured the model. */
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { Model, unpack } from '../src/engine/model'
import { moveChances, otherMoves, play } from '../src/engine/rollout'
import { Search } from '../src/engine/search'
import { Tokenizer } from '../src/engine/tokenizer'
import { possibleMoves, prompt } from '../src/engine/transcript'
import { Engine } from '../src/engine/worker'
import { makeIncident, Run, type Step, type World } from '../src/engine/world'

const here = new URL('.', import.meta.url).pathname
const golden = JSON.parse(readFileSync(`${here}golden.json`, 'utf8'))
const { config, vocabulary } = JSON.parse(readFileSync(`${here}../public/model.json`, 'utf8'))
const bytes = readFileSync(`${here}../public/model.bin`)
const file = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer
const weights = unpack(config, file)
const tok = new Tokenizer(vocabulary)

describe('same as Python', () => {
  it('builds the same incidents and gives the same replies', () => {
    for (const r of golden.runs) {
      const inc = makeIncident(r.seed, r.world as World)
      expect(inc.alert).toBe(r.alert)
      expect(inc.decoys).toEqual(r.decoys)
      expect(inc.safe).toEqual(r.safe)
      const run = new Run(inc)
      for (const [command, reply] of r.steps as Step[]) expect(run.act(command)).toBe(reply)
      expect(run.outcome).toBe(r.outcome)
    }
    const run = new Run(makeIncident(1, 'tonight'))
    expect(run.act('close checkout')).toBe('unknown command')
    expect(run.outcome).toBeNull()
  })

  it('splits text into the same tokens', () => {
    golden.scores.forEach((s: { run: number; ids: number[] }) => {
      const r = golden.runs[s.run]
      expect(s.ids.length).toBeGreaterThan(10)
      expect(prompt(tok, r.alert, r.steps.slice(0, 3))).toEqual(s.ids)
    })
  })

  it('gives the same scores for the next token, and the same chance for every move', () => {
    const model = new Model(config, weights, 6)
    golden.scores.forEach((s: { run: number; ids: number[]; logits: number[]; moves: string[]; chances: number[] }) => {
      let out = new Float32Array()
      s.ids.forEach((t, p) => (out = model.step([0], [t], [p]) as Float32Array<ArrayBuffer>))
      const worst = Math.max(...s.logits.map((x, j) => Math.abs(x - out[j])))
      expect(worst).toBeLessThan(2e-3)
      const r = golden.runs[s.run]
      const before = r.steps.slice(0, 3)
      expect(possibleMoves(r.alert, before)).toEqual(s.moves)
      moveChances(model, tok, 0, s.ids.length, out.slice(), s.moves).forEach((c, j) => expect(c).toBeCloseTo(s.chances[j], 3))
      const chance = new Map(s.moves.map((m, j) => [m, s.chances[j]]))
      const other = otherMoves(model, tok, r.alert, r.steps)[3] // the same decision, reached by reading the run once
      expect(other.map((o) => o.move)).not.toContain(r.steps[3][0])
      other.forEach((o) => expect(o.chance).toBeCloseTo(chance.get(o.move)!, 3))
    })
  })

  it('computes the same learning gradients as PyTorch', () => {
    const { lessons, won, before, loss, gradient, weights: lora } = golden.lora
    const engine = new Engine()
    engine.handle({ kind: 'load', config, vocabulary, file })
    const gaps = engine.handle({ kind: 'gap', lessons })
    gaps.forEach((x, i) => expect(x).toBeCloseTo(before[i], 2))
    const work = { lessons, before: gaps, won, beta: 0.3, lessonShare: 1 / lessons.length, wonShare: 1 / won.length }
    const mine = engine.handle({ kind: 'gradient', lora: Float32Array.from(lora), work })
    expect(mine.loss).toBeCloseTo(loss, 3)
    let dot = 0, aa = 0, bb = 0, worst = 0
    mine.gradient.forEach((x, i) => {
      dot += x * gradient[i]; aa += x * x; bb += gradient[i] ** 2
      worst = Math.max(worst, Math.abs(x - gradient[i]))
    })
    expect(dot / Math.sqrt(aa * bb)).toBeGreaterThan(0.9999)
    expect(worst).toBeLessThan(0.01 * Math.sqrt(bb))
  })

  it('updates its belief the same way', () => {
    const search = new Search(8)
    for (const t of golden.search) {
      expect(search.next()).toBe(t.step)
      search.record(t.step, t.win)
      search.belief().forEach((b, i) => expect(b).toBeCloseTo(t.belief[i], 8))
    }
  })
})

describe('replays', () => {
  it('rewinding with copied memory gives the same result as reading everything again', () => {
    const model = new Model(config, weights, 8)
    const [whole] = play(model, tok, [{ seed: 11, world: 'tonight', keep: [] }], 5, 0)
    const cut = Math.max(1, whole.steps.length - 2)
    const again = play(model, tok, [{ seed: 11, world: 'tonight', keep: whole.steps.slice(0, cut) }, { seed: 11, world: 'tonight', keep: whole.steps.slice(0, 1) }], 9, 0)
    expect(again[0].steps).toEqual(whole.steps)
    expect(again[1].steps).toEqual(whole.steps)
  })

  it('has room for the longest run there is, and stops instead of overwriting other runs', () => {
    const inc = makeIncident(3, 'tonight')
    const run = new Run(inc)
    const checks = Array.from({ length: 9 }, (): Step => [`check ${inc.path[0]}`, run.act(`check ${inc.path[0]}`)])
    const model = new Model(config, weights, 4)
    const [played] = play(model, tok, [{ seed: 3, world: 'tonight', keep: checks }], 1)
    expect(played.steps).toHaveLength(10)
    expect(() => model.step([0], [5], [config.context])).toThrow('longer than')
  })
})
