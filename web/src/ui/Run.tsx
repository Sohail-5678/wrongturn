import { useCallback, useEffect, useRef, useState } from 'react'
import { rate, type Lab, type Option, type Rescue } from '../engine/lab'
import type { Played } from '../engine/rollout'
import type { Step, World } from '../engine/world'
import { boot } from './boot'
import { cause, damage, ending, incidentOf } from './explain'
import type { Trained } from './Learn'
import { COLUMNS, Scene } from './scene'

type Phase = 'loading' | 'playing' | 'solved' | 'failed' | 'searching' | 'found' | 'nowhere' | 'saved' | 'tried' | 'broken'

/** The first incident is a fixed one, because it shows the pattern well. All others are random. */
export const FIRST = { seed: 225_240, luck: 3 }
export const TRIES = 200 // how often the old and the new model play it, to compare them
const BUDGET = 64
const SURE = 0.95
const TONIGHT: World = 'tonight'

const wait = (ms: number) => new Promise<void>((done) => setTimeout(done, ms))
const percent = (x: number) => `${Math.round(x * 100)}%`

interface Case {
  seed: number
  played: Played
  solvedFirst: number // how many other incidents it solved before this one
}

interface Props {
  onReady: (lab: Lab) => void
  trained: Trained | null
  again: number // goes up when the visitor wants to see the first incident once more
  waiting: boolean // the learning part has the engine
  onSearch: (busy: boolean) => void
}

export function Run({ onReady, trained, again, waiting, onSearch }: Props) {
  const section = useRef<HTMLElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const nodes = useRef<(HTMLElement | null)[]>([])
  const scene = useRef<Scene>(null)
  const lab = useRef<Lab>(null)
  const turn = useRef(0) // goes up with every new incident, so that old animations know to stop
  const hurry = useRef(false)
  const rescue = useRef<Promise<Rescue>>(null)

  const [phase, setPhase] = useState<Phase>('loading')
  const [weights, setWeights] = useState(0)
  const [current, setCurrent] = useState<Case | null>(null)
  const [steps, setSteps] = useState<readonly Step[]>([])
  const [typing, setTyping] = useState('')
  const [guess, setGuess] = useState<number | null>(null)
  const [tally, setTally] = useState<{ wins: number[]; losses: number[]; belief: number[] } | null>(null)
  const [answer, setAnswer] = useState<{ step: number; sure: number; replays: number; ms: number } | null>(null)
  const [options, setOptions] = useState<Option[]>([])
  const [taken, setTaken] = useState<Option | null>(null) // the move played instead of the wrong turn
  const [error, setError] = useState('')

  const show = useCallback(async (mine: number, from: number, all: readonly Step[]) => {
    hurry.current = matchMedia('(prefers-reduced-motion: reduce)').matches
    for (let i = from; i < all.length; i++) {
      const [command] = all[i]
      if (!hurry.current) {
        for (let c = 1; c <= command.length && !hurry.current; c++) {
          setTyping(command.slice(0, c))
          await wait(16)
          if (turn.current !== mine) return false
        }
        await wait(hurry.current ? 0 : 170)
      }
      if (turn.current !== mine) return false
      setTyping('')
      setSteps(all.slice(0, i + 1))
      scene.current!.setSteps(i + 1)
      await wait(hurry.current ? 0 : 330)
    }
    return turn.current === mine
  }, [])

  /** Give the agent an incident. Random ones are drawn until it loses one, because a won run has no wrong turn. */
  const start = useCallback(async (choice?: { seed: number; luck: number }) => {
    const mine = ++turn.current
    const l = lab.current!
    setPhase('playing')
    ;[setGuess, setTally, setAnswer].forEach((set) => set(null))
    setSteps([])
    setTyping('')
    setOptions([])
    scene.current!.clear()

    let found: Case
    if (choice) {
      const [played] = await l.pool.play([{ seed: choice.seed, world: TONIGHT, keep: [] }], choice.luck)
      found = { seed: choice.seed, played, solvedFirst: 0 }
    } else {
      const seeds = Array.from({ length: 24 }, () => 100_000 + l.rng.below(800_000))
      const played = await l.attempt(seeds, TONIGHT)
      const at = Math.max(0, played.findIndex((p) => !p.success))
      found = { seed: seeds[at], played: played[at], solvedFirst: at }
    }
    if (turn.current !== mine) return
    setCurrent(found)
    const { played, seed } = found
    if (!played.success) rescue.current = l.rescue([{ seed, world: TONIGHT, steps: played.steps }]).then((r) => r[0])
    if (!(await show(mine, 0, played.steps))) return
    scene.current!.finish(played.success)
    setPhase(played.success ? 'solved' : 'failed')
  }, [show])

  useEffect(() => {
    let gone = false
    const s = new Scene(canvas.current!, (x, y) => {
      nodes.current.forEach((n, i) => n && (n.style.transform = `translate(${x[i]}px, ${y[i]}px)`))
    })
    scene.current = s
    const count = setInterval(() => setWeights(Math.round(s.shownWeights)), 60) // the file pads one matrix, so the end value is set below
    boot(s)
      .then(async (l) => {
        if (gone) return l.pool.close()
        lab.current = l
        while (s.shownWeights < l.pool.weights && !gone) await wait(40)
        clearInterval(count)
        setWeights(l.pool.weights)
        await wait(350)
        await s.fold()
        if (gone) return
        onReady(l)
        await start(FIRST)
      })
      .catch((e: Error) => {
        setError(e.message)
        setPhase('broken')
      })
    return () => {
      gone = true
      turn.current++
      clearInterval(count)
      s.close()
    }
  }, [onReady, start])

  /** Same incident, same dice. After training, only the weights are different. A run is never searched with other weights. */
  useEffect(() => {
    if (lab.current) void start(FIRST)
  }, [again, trained, start])

  /** The lists are below the picture. Bring the picture back into view when something new happens there. */
  const lookUp = () => section.current!.getBoundingClientRect().top < -60 && section.current!.scrollIntoView()

  const search = async (picked: number | null) => {
    setGuess(picked)
    setPhase('searching')
    lookUp()
    onSearch(true)
    try {
      await rewind(turn.current)
    } finally {
      onSearch(false)
    }
  }

  const rewind = async (mine: number) => {
    const l = lab.current!
    const r = await rescue.current!
    let ms = 0
    while (r.search.used < BUDGET && (!r.search.used || r.search.answer().sure < SURE)) {
      const t = performance.now()
      const done = await l.look(r, 4)
      ms += performance.now() - t
      if (turn.current !== mine) return
      done.forEach((d, i) => scene.current!.fly(d.step, d.played.steps.length, d.played.success, l.rng.u32(), i * 70))
      const belief = r.search.belief()
      const chances = r.steps.map((_, j) => belief.reduce((sum, b, edge) => sum + b * r.search.chance(edge, j + 1), 0))
      scene.current!.setHeights(chances, belief)
      setTally({ wins: [...r.search.wins], losses: [...r.search.losses], belief })
      await wait(matchMedia('(prefers-reduced-motion: reduce)').matches ? 60 : 270)
      if (turn.current !== mine) return
    }
    const { step, sure } = r.search.answer()
    const replays = r.search.used
    if (step) {
      await l.findBetter([{ rescue: r, step }])
      if (turn.current !== mine) return
      setOptions([...r.options[step - 1]].sort((a, b) => rate(b) - rate(a) || b.chance - a.chance))
      scene.current!.markLost(step)
    }
    setAnswer({ step, sure, replays, ms })
    setPhase(step ? 'found' : 'nowhere')
  }

  /** Play another move at the wrong turn, and let the agent finish on its own. One try, whatever comes of it. */
  const reroute = async (option: Option) => {
    const mine = ++turn.current // stops an earlier replay that is still being shown
    const l = lab.current!
    const r = await rescue.current!
    const { step } = answer!
    const [{ played: end }] = await l.replay([{ rescue: r, step, option }])
    if (turn.current !== mine) return
    setTaken(option)
    setPhase(end.success ? 'saved' : 'tried')
    setSteps(end.steps.slice(0, step - 1))
    scene.current!.reroute(step, end.steps.length, end.success)
    setCurrent({ ...current!, played: end })
    lookUp()
    await show(mine, step - 1, end.steps)
  }

  const inc = current && incidentOf(current.seed, TONIGHT)
  const best = options[0]
  const rematch = trained && current?.seed === FIRST.seed && `In ${TRIES} tries, the old model solved this incident ${trained.before} times and the one you just trained ${trained.after} times.`
  const wrong = answer?.step ?? 0
  const text = copy()

  function copy(): { title: string; body: React.ReactNode } {
    switch (phase) {
      case 'loading':
        return {
          title: 'A language model is moving into this tab',
          body: <><b className="count">{weights.toLocaleString('en-US')}</b> weights so far, each one a point. It was trained from scratch and it runs on your machine. No server, no API key.</>,
        }
      case 'playing':
        return {
          title: inc ? `${inc.clock}. ${inc.entry} is failing.` : 'Looking for trouble…',
          body: inc && <>{percent(inc.services.get(inc.entry)!.err / 100)} of its requests end in an error. A small AI agent is on call and has {COLUMNS} steps to find the cause and fix it.</>,
        }
      case 'solved':
        return { title: 'It solved this one.', body: <>{ending(inc!, current!.played.steps, 'resolved')} {rematch ? `${rematch} This time only the weights are different.` : 'There is no wrong turn to find here.'}</> }
      case 'failed':
        return { title: 'It lost. Which step did it?', body: <>{ending(inc!, current!.played.steps, current!.played.outcome)} {rematch && `${rematch} `}{current!.solvedFirst > 0 && `It solved ${current!.solvedFirst} other${current!.solvedFirst > 1 ? 's' : ''} before this one. `}Pick the step you think lost the run, or let the search find it.</> }
      case 'searching': {
        const n = tally ? [...tally.wins, ...tally.losses].reduce((a, b) => a + b, 0) : 0
        return { title: 'Rewinding to find out', body: <><b className="count">{n}</b> replays so far. Each one goes back to a step, makes the agent do something else there, and lets it carry on alone. Saved runs rise. Lost ones sink.</> }
      }
      case 'found':
        return {
          title: `Step ${wrong} lost this run.`,
          body: <>{percent(answer!.sure)} sure after {answer!.replays} replays, which took {(answer!.ms / 1000).toFixed(1)} s to compute. {guess !== null && (guess === wrong ? 'You had it right. ' : `You said step ${guess}. `)}{damage(inc!, current!.played.steps, wrong)}</>,
        }
      case 'nowhere':
        return { title: 'No single step could have saved it.', body: <>After {answer!.replays} replays, no step stands out: whatever the agent changes, it goes on to lose this one. The cause was {cause(inc!)}.</> }
      case 'saved':
        return { title: 'Saved by one different move.', body: <>{wrong > 2 ? `Steps 1 to ${wrong - 1} are the same as before. ` : wrong === 2 ? 'Step 1 is the same as before. ' : ''}At step {wrong} it ran <code>{taken!.move}</code> instead, and the agent did the rest on its own. That move has saved {taken!.wins} of {taken!.tries} replays.</> }
      case 'tried':
        return { title: 'This try lost as well.', body: <>At step {wrong} it ran <code>{taken!.move}</code> instead. {ending(inc!, current!.played.steps, current!.played.outcome)} That move has saved {taken!.wins} of {taken!.tries} replays.</> }
      case 'broken':
        return { title: 'The model could not start here.', body: <>{error}. A current version of Chrome, Edge, Firefox or Safari on a laptop should work.</> }
    }
  }

  const open = phase === 'failed' && !waiting
  const other = phase === 'saved' || phase === 'tried' // the run on the stage is no longer the lost one
  return (
    <section ref={section} className={`run ${phase}`} id="run" aria-label="Watch the agent fail and find out where">
      <div className="say" aria-live="polite" aria-busy={phase === 'loading' || phase === 'searching'}>
        <h1 key={text.title}>{text.title}</h1>
        <p>{text.body}</p>
        <div className="acts">
          {phase === 'playing' && <button className="quiet" onClick={() => (hurry.current = true)}>Skip ahead</button>}
          {waiting && phase !== 'playing' && phase !== 'loading' && <button disabled>Waiting for the learning below</button>}
          {!waiting && phase === 'failed' && <button onClick={() => search(null)}>Find the wrong turn</button>}
          {!waiting && (phase === 'found' || phase === 'tried') && best && rate(best) > 0.5 && <button onClick={() => reroute(best)}>Take the other turn</button>}
          {!waiting && phase === 'saved' && <a className="button" href="#learn">Let it learn from this</a>}
          {!waiting && ['found', 'nowhere', 'saved', 'tried', 'solved', 'failed'].includes(phase) && <button className="quiet" onClick={() => start()}>Another incident</button>}
        </div>
      </div>

      <div className="stage">
        <canvas ref={canvas} aria-hidden="true" />
        {phase !== 'loading' && phase !== 'broken' && <><span className="top">saved</span><span className="low">lost</span></>}
        {Array.from({ length: COLUMNS }, (_, i) => (
          <i key={i} ref={(n) => void (nodes.current[i] = n)} aria-hidden="true"
            className={i < steps.length ? `node ${i + 1 === wrong && phase !== 'searching' ? 'wrong' : ''} ${other && i + 1 > wrong ? 'gone' : ''} ${i + 1 === guess ? 'guess' : ''}` : 'node none'} />
        ))}
        <ol className="steps">
          {Array.from({ length: COLUMNS }, (_, i) => {
            const step = steps[i]
            const live = i === steps.length && typing
            const n = tally ? tally.wins[i + 1] + tally.losses[i + 1] : 0
            const lost = phase === 'found' && i + 1 > wrong
            return (
              <li key={i} className={`${i + 1 === wrong && (phase === 'found' || other) ? 'wrong' : ''} ${lost ? 'after' : ''} ${other && i + 1 >= wrong ? 'fresh' : ''}`}>
                <button disabled={!open || !step} onClick={() => search(i + 1)} aria-label={step || live ? undefined : `Step ${i + 1}, not used`}>
                  {(step || live) && <>
                    <span className="n"><span className="unseen">Step </span>{i + 1}{guess === i + 1 && <em> your guess</em>}</span>
                    <Command text={live ? typing : step[0]} />
                    <span className="reply">{step && <><span className="unseen">, the reply was: </span>{step[1]}</>}</span>
                  </>}
                  {n > 0 && !other && <span className="tally"><meter min={0} max={1} value={tally!.belief[i + 1]} aria-hidden="true" /><b>{tally!.wins[i + 1]} of {n}</b> saved</span>}
                </button>
              </li>
            )
          })}
        </ol>
      </div>

      {(phase === 'found' || other) && <div className="other">
        <h2>What else could it have done at step {wrong}? Pick one and watch.</h2>
        <ul>{options.map((o) => (
          <li key={o.move} className={`${o === best && rate(o) > 0.5 ? 'best' : ''} ${other && o === taken ? 'taken' : ''}`}>
            <button disabled={waiting} onClick={() => reroute(o)}>
              <code>{o.move}</code>
              <span className="bar" style={{ '--w': o.tries ? o.wins / o.tries : 0 } as React.CSSProperties} />
              <span>{o.tries ? `saved ${o.wins} of ${o.tries}` : 'not tried'}</span>
              <small>the agent picks it {o.chance < 0.01 ? 'under 1%' : percent(o.chance)} of the time</small>
            </button>
          </li>
        ))}</ul>
      </div>}
    </section>
  )
}

function Command({ text }: { text: string }) {
  const [verb, name] = text.split(' ')
  return <span className="command"><b>{verb}</b>{name && ` ${name}`}</span>
}
