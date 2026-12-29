import { useEffect, useRef, useState } from 'react'
import { countWeights } from '../engine/model'
import { GOOD_MOVE, lessonsFrom, rate, type Lab, type Rescue } from '../engine/lab'
import type { Won } from '../engine/worker'
import { makeIncident, type Step } from '../engine/world'
import { Live } from './Live'
import { FIRST, TRIES } from './Run'
import { Sky } from './sky'

const UNSEEN = 400 // incidents used only for testing, before and after
const LOSSES = 100 // failed runs to learn from
const EFFORT = 130 // all the work for one failed run, counted in plain runs. Measured, only used to guess the time
const FIRST_TEST = 0
const FIRST_LESSON = 50_000

const percent = (x: number) => `${Math.round(x * 100)}%`
const number = (x: number) => x.toLocaleString('en-US')
const range = (from: number, n: number) => Array.from({ length: n }, (_, i) => from + i)
const share = (won: boolean[]) => won.filter(Boolean).length / won.length

const ORDER = ['idle', 'before', 'fail', 'find', 'fix', 'learn', 'after', 'done'] as const
type Stage = (typeof ORDER)[number]

interface Numbers {
  before?: number // success tonight before learning
  after?: number
  book?: number // the same for textbook incidents
  bookAfter?: number
  played: boolean[]
  rescues: Rescue[]
  open: number // runs whose search is not finished
  replays: number
  lessons?: number
  losses: number[]
  total: number
  speed?: number // runs per second on this machine
  seconds?: number
}
/** How often the first incident of the page is solved, before and after training. */
export interface Trained {
  before: number
  after: number
}
const NOTHING: Numbers = { played: [], rescues: [], open: LOSSES, replays: 0, losses: [], total: 60 }

interface Props {
  lab: Lab | null
  waiting: boolean // the search at the top of the page has the engine
  onWork: (busy: boolean) => void
  onTrained: (t: Trained | null) => void
  onPlay: () => void
}

export function Learn({ lab, waiting, onWork, onTrained, onPlay }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const map = useRef<HTMLCanvasElement>(null)
  const sky = useRef<Sky>(null)
  const [stage, setStage] = useState<Stage>('idle')
  const [n, setN] = useState(NOTHING)
  const [error, setError] = useState('')
  const add = (x: Partial<Numbers>) => setN((old) => ({ ...old, ...x }))
  const at = ORDER.indexOf(stage)

  useEffect(() => {
    sky.current = new Sky(canvas.current!, UNSEEN)
    return () => sky.current!.close()
  }, [])

  const go = async () => {
    const l = lab!
    const start = performance.now()
    const used = l.replays
    let last = start
    l.onReplays = (won) => {
      const now = performance.now()
      sky.current!.replays(won, Math.min(1.5, (now - last) / 1000))
      last = now
    }
    const first = async () => (await l.attempt(Array(TRIES).fill(FIRST.seed))).filter((p) => p.success).length
    setN(NOTHING)
    setError('')
    onWork(true)
    try {
      await l.pool.use(null) // always begin with the original model
      onTrained(null)
      setStage('before')
      const won = (await l.attempt(range(FIRST_TEST, UNSEEN))).map((p) => p.success)
      const book = share((await l.attempt(range(FIRST_TEST, 200), 'textbook')).map((p) => p.success))
      sky.current!.show(won, 1.4)
      const firstBefore = await first()
      add({ before: share(won), book, speed: (UNSEEN + 200 + TRIES) / ((performance.now() - start) / 1000) })

      setStage('fail')
      const lost: { seed: number; world: 'tonight'; steps: readonly Step[] }[] = []
      const kept: Won[] = [] // runs it won on the way: training rereads them, so that it does not forget what works
      const played: boolean[] = []
      const from = FIRST_LESSON + l.rng.below(1000) * 500
      while (lost.length < LOSSES) {
        const seeds = range(from + played.length, 40)
        const done = await l.attempt(seeds)
        for (const [i, p] of done.entries()) {
          if (lost.length === LOSSES) break
          played.push(p.success)
          if (p.success) kept.push({ alert: makeIncident(seeds[i], 'tonight').alert, steps: p.steps })
          else lost.push({ seed: seeds[i], world: 'tonight', steps: p.steps })
        }
        l.onReplays(done.map((p) => p.success))
        add({ played: [...played] })
      }

      setStage('find')
      const rescues = await l.rescue(lost)
      add({ rescues })
      await l.findAll(rescues, 64, 0.95, 4, (open) => add({ open, replays: l.replays - used }))

      setStage('fix')
      const useful = rescues.filter((r) => r.search.answer().step)
      const better = await l.findBetter(useful.map((rescue) => ({ rescue, step: rescue.search.answer().step })), 24, 4, () => add({ replays: l.replays - used }))
      const lessons = lessonsFrom(useful, better)
      add({ lessons: lessons.length })

      setStage('learn')
      const losses: number[] = []
      await l.learn(lessons, kept, {}, (s) => {
        losses.push(s.loss)
        add({ total: s.total, losses: [...losses] })
        paint(map.current!, s.lora)
      })

      setStage('after')
      const again = (await l.attempt(range(FIRST_TEST, UNSEEN))).map((p) => p.success)
      const bookAfter = share((await l.attempt(range(FIRST_TEST, 200), 'textbook')).map((p) => p.success))
      const firstAfter = await first()
      sky.current!.show(again)
      add({ after: share(again), bookAfter, seconds: (performance.now() - start) / 1000, replays: l.replays - used })
      setStage('done')
      onTrained({ before: firstBefore, after: firstAfter })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setStage('idle')
    } finally {
      l.onReplays = null
      onWork(false)
    }
  }

  const undo = async () => {
    await lab!.pool.use(null)
    onTrained(null)
    map.current!.getContext('2d')!.clearRect(0, 0, 576, 64)
    setStage('idle')
    setN(NOTHING)
  }

  const weights = lab ? countWeights(lab.config) : 0
  const steps: { key: Stage; title: string; live: string; text: string; draw: (c: CanvasRenderingContext2D, w: number, h: number) => void }[] = [
    { key: 'fail', title: 'Fail', live: `${n.played.filter((w) => !w).length} lost of ${n.played.length}`, text: `It handles random incidents until it has lost ${LOSSES}. Each dot is one run.`, draw: (c, w, h) => dots(c, w, h, n.played) },
    { key: 'find', title: 'Find the wrong turn', live: `${LOSSES - n.open} of ${LOSSES} found`, text: 'One row per lost run, one mark per step. Red shows where the search suspects the wrong turn.', draw: (c, w, h) => rows(c, w, h, n.rescues) },
    { key: 'fix', title: 'Find a better move', live: n.lessons === undefined ? 'testing other moves' : `${n.lessons} lessons`, text: 'How often the best other move saves each run. Above the line, it becomes a lesson.', draw: (c, w, h) => bars(c, w, h, n.rescues, at >= ORDER.indexOf('fix')) },
    { key: 'learn', title: 'Train on those moments', live: `step ${n.losses.length} of ${n.total}`, text: 'The better move becomes more likely than the old one. It also rereads runs it won, to keep what works. Lower is better.', draw: (c, w, h) => curve(c, w, h, n.losses, n.total) },
    { key: 'after', title: 'Test again', live: n.after === undefined ? 'same incidents, new weights' : `${percent(n.before!)} to ${percent(n.after)}`, text: 'White: incidents like tonight’s. Blue: the textbook ones it was raised on.', draw: (c, w, h) => slopes(c, w, h, n) },
  ]

  return (
    <section className={`learn ${stage}`} id="learn">
      <div className="say" aria-live="polite">
        <h2 key={stage === 'done' ? 'b' : 'a'}>{stage === 'done' ? `From ${percent(n.before!)} to ${percent(n.after!)}, by studying its own runs.` : 'Now let it learn from its wrong turns.'}</h2>
        <p>
          {error ? `It stopped: ${error}` : stage === 'done'
            ? <>That is on {UNSEEN} incidents it never trained on. Textbook incidents went from {percent(n.book!)} to {percent(n.bookAfter!)}{n.bookAfter! > n.book! - 0.03 ? ', so it did not forget what it knew' : ', so it paid a small price on what it knew before'}. This tab did all of it: {number(n.replays)} replays and {n.total} training steps in {n.seconds!.toFixed(0)} seconds.</>
            : <>Tonight is messier than the textbook it learned from, and it loses more than 40% of its incidents. Press start. It will fail {LOSSES} times, find the wrong turn in each lost run, and train itself on those moments. All of it happens in this tab.</>}
        </p>
        <div className="acts">
          {stage === 'idle' && <button onClick={go} disabled={!lab || waiting}>{!lab ? 'Waiting for the model' : waiting ? 'Waiting for the search above' : 'Start learning'}</button>}
          {stage !== 'idle' && stage !== 'done' && <button disabled>{n.speed ? `Working, about ${Math.ceil((LOSSES * EFFORT) / n.speed / 5) * 5} seconds` : 'Testing it first'}</button>}
          {stage === 'done' && <><button onClick={onPlay}>Send it back to the first incident</button><button className="quiet" onClick={undo} disabled={waiting}>Undo the training</button></>}
        </div>
      </div>

      <div className="sky">
        <canvas ref={canvas} role="img" aria-label={n.before === undefined ? `${UNSEEN} incidents, not played yet` : `${UNSEEN} unseen incidents. Solved before learning: ${percent(n.before)}.${n.after === undefined ? '' : ` After: ${percent(n.after)}.`}`} />
        {n.before !== undefined && <p className="score"><b>{percent(n.after ?? n.before)}</b>of {UNSEEN} unseen incidents solved, {n.after === undefined ? 'before' : 'after'} learning</p>}
      </div>

      <ol className="stages">
        {steps.map((s) => {
          const mine = ORDER.indexOf(s.key)
          return (
            <li key={s.key} className={at > mine ? 'past' : at === mine ? 'now' : ''}>
              <Live draw={s.draw} label={`${s.title}: ${at >= mine ? s.live : 'not started'}`} />
              <h3>{s.title}</h3>
              <p className="live">{at >= mine ? s.live : '\u00a0'}</p>
              <p>{s.text}</p>
            </li>
          )
        })}
      </ol>
      <figure className="adapter">
        <canvas ref={map} width={576} height={64} role="img" aria-label="The numbers that training changes" />
        <figcaption>{n.losses.length ? 'Each point is one of the 36,864 numbers it is changing, from layer 1 on the left to layer 4 on the right.' : `The 36,864 numbers that training will change appear here. The model’s own ${weights ? number(weights) : ''} weights stay as they are.`}</figcaption>
      </figure>
    </section>
  )
}

/** Shows the adapter as it is: one pixel per number, bright where training has moved it furthest. */
function paint(canvas: HTMLCanvasElement, lora: Float32Array): void {
  const c = canvas.getContext('2d')!
  const image = c.createImageData(576, 64)
  const layer = lora.length / 4
  let top = 0
  for (const x of lora) top = Math.max(top, Math.abs(x))
  for (let i = 0; i < lora.length; i++) {
    const l = Math.floor(i / layer)
    const j = i - l * layer
    const x = l * 144 + Math.floor(j / 64)
    const v = Math.abs(lora[i] / top) ** 0.8
    image.data.set(lora[i] > 0 ? [184, 214, 255, Math.min(255, v * 330)] : [74, 110, 255, Math.min(255, v * 330)], 4 * ((j % 64) * 576 + x))
  }
  c.putImageData(image, 0, 0)
}

// ---- one small instrument per stage, all of them drawn from the real numbers ----

type Draw = CanvasRenderingContext2D
const ice = (a: number) => `rgb(184 214 255 / ${a})`
const ember = (a: number) => `rgb(255 92 52 / ${a})`
const bone = (a: number) => `rgb(238 236 226 / ${a})`

function dots(c: Draw, w: number, h: number, played: boolean[]): void {
  const size = Math.sqrt((w * h) / 260)
  const across = Math.floor(w / size)
  const count = Math.max(played.length, across * Math.floor(h / size))
  for (let i = 0; i < count; i++) {
    c.fillStyle = i >= played.length ? ice(0.1) : played[i] ? ice(0.9) : ember(1)
    c.beginPath()
    c.arc(((i % across) + 0.5) * size, (Math.floor(i / across) + 0.5) * size, i >= played.length ? 1 : size * 0.25, 0, 7)
    c.fill()
  }
}

function rows(c: Draw, w: number, h: number, rescues: Rescue[]): void {
  const across = 4
  const down = LOSSES / across
  const wide = (w + 12) / across
  const high = h / down
  const mark = (wide - 12) / 10
  for (let i = 0; i < LOSSES; i++) {
    const r = rescues[i]
    const belief = r?.search.belief()
    const done = r && r.search.answer().sure >= 0.95
    for (let s = 0; s < (r ? r.steps.length : 10); s++) {
      const b = belief?.[s + 1] ?? 0
      c.fillStyle = !r ? ice(0.1) : b > 0.03 ? ember(0.25 + 0.75 * b) : done && s + 1 < r.search.answer().step ? bone(0.62) : ice(0.17)
      c.fillRect((i % across) * wide + s * mark, Math.floor(i / across) * high, mark - 1, Math.max(1.4, high - 1.7))
    }
  }
}

function bars(c: Draw, w: number, h: number, rescues: Rescue[], on: boolean): void {
  const pitch = w / LOSSES
  for (let i = 0; i < LOSSES; i++) {
    const r = rescues[i]
    const step = on && r ? r.search.answer().step : 0
    const best = step ? r.best(step) : null
    const v = best ? rate(best) : 0
    c.fillStyle = v > GOOD_MOVE ? ice(0.9) : v ? ember(0.85) : ice(0.12)
    const high = Math.max(1.5, v * h)
    c.fillRect(i * pitch, h - high, Math.max(1, pitch - 0.8), high)
  }
  c.fillStyle = bone(0.5)
  c.fillRect(0, h * (1 - GOOD_MOVE), w, 1)
}

function curve(c: Draw, w: number, h: number, losses: number[], total: number): void {
  c.fillStyle = ice(0.14)
  c.fillRect(0, h - 1, w, 1)
  if (losses.length < 2) return
  const top = Math.max(0.75, ...losses)
  const x = (i: number) => (i / (total - 1)) * (w - 4) + 2
  const y = (v: number) => h - 3 - (v / top) * (h - 8)
  c.beginPath()
  losses.forEach((v, i) => c.lineTo(x(i), y(v)))
  c.lineWidth = 2
  c.lineJoin = 'round'
  c.strokeStyle = ice(1)
  c.stroke()
  c.lineTo(x(losses.length - 1), h)
  c.lineTo(x(0), h)
  c.fillStyle = ice(0.1)
  c.fill()
  c.fillStyle = bone(1)
  c.beginPath()
  c.arc(x(losses.length - 1), y(losses.at(-1)!), 3.5, 0, 7)
  c.fill()
}

function slopes(c: Draw, w: number, h: number, n: Numbers): void {
  const y = (v: number) => h - 6 - v * (h - 12)
  for (const v of [0, 0.5, 1]) {
    c.fillStyle = ice(0.12)
    c.fillRect(0, y(v), w, 1)
  }
  const line = (a: number | undefined, b: number | undefined, colour: string) => {
    if (a === undefined) return
    c.strokeStyle = c.fillStyle = colour
    c.lineWidth = 2.5
    const ends = [[w * 0.12, y(a)], ...(b === undefined ? [] : [[w * 0.88, y(b)]])]
    c.beginPath()
    ends.forEach(([px, py]) => c.lineTo(px, py))
    c.stroke()
    for (const [px, py] of ends) {
      c.beginPath()
      c.arc(px, py, 4.5, 0, 7)
      c.fill()
    }
  }
  line(n.book, n.bookAfter, ice(0.75))
  line(n.before, n.after, bone(1))
}
