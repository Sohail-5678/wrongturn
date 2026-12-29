import data from '../../../results/summary.json'
import { Plot, Table } from './Plot'
import { Strip } from './Strip'

const { find, learn, softer } = data
const percent = (x: number) => `${Math.round(x * 100)}%`
const number = (x: number) => Math.round(x).toLocaleString('en-US')
const method = (name: string) => find.methods.find((m) => m.name.startsWith(name))!
const exact = (x: number) => `${+(x * 100).toFixed(1)}%`
const lucky = softer.luck['0.05'] as Record<string, { right: number; replays: number }> // a simulated world where hopeless replays still win now and then
const bestHalving = softer.halving.map((name) => ({ tries: name.match(/\d+/)![0], ...lucky[name] })).sort((a, b) => b.right - a.right)[0]
const claims = find.calibration.at(-1)!
const cliff = (x: number) => find.cliff.mean.find((m) => m.x === x)!.y

const RULES: Record<string, string> = {
  'wrong turn': 'the wrong turn', 'step before': 'the step before it', both: 'both of these', 'random step': 'a random step', 'every step': 'every step',
  'whole run': 'the whole run', 'won runs only': 'no lessons at all',
}
const called = (r: { rule: string; runs: number }) => RULES[r.rule] + (r.runs < learn.runs ? `, ${r.runs} runs` : '')
const same = (a: { rule: string; runs: number }, b: { rule: string; runs: number }) => a.rule === b.rule && a.runs === b.runs
const best = learn.rows.filter((r, i) => learn.rows.findIndex((x) => same(x, r)) === i) // sorted by result, so the first one of each rule is its better setting
const rule = (of: (typeof best)[number], won: boolean) => learn.rows.find((r) => same(r, of) && r.won_runs === won)
const show = (x?: number) => (x === undefined ? '' : exact(x))
const top = (name: string) => best.find((r) => r.rule === name && r.runs === learn.runs)!
const turn = learn.rows.find((r) => r.rule === 'wrong turn' && r.runs === learn.runs && r.won_runs)!
const without = learn.rows.find((r) => r.rule === 'wrong turn' && r.runs === learn.runs && !r.won_runs)!
const few = learn.rows.find((r) => r.runs < learn.runs) // as many lessons as a random step gives
const likeliest = Math.min(...learn.rows.filter((r) => r.won_runs && r.lessons).map((r) => r.tonight_greedy))

export function Results() {
  const s = find.search
  return (
    <section className="results day" id="results">
      <div className="dawn" aria-hidden="true" />
      <div className="open">
        <h2>By morning: what was measured</h2>
        <p>Everything above runs once, on your machine, with a bit of luck in it. Below are the careful versions: fixed seeds, hundreds of runs, and simpler methods to compare with. The scripts and the raw numbers are in the repository.</p>
      </div>

      <article>
        <div>
          <h3>One step decides the run.</h3>
          <p>In {find.runs} lost runs, every single step was replayed {find.truth_replays} times with a different move. At the wrong turn, doing something else still saved {percent(cliff(0))} of the replays. One step later it saved {percent(cliff(1))}.</p>
          <p>It comes early, too. On average the agent worked on for {Math.round(find.distance.mean)} more steps after the run was already lost, so the end of the log says little about the cause.</p>
          <p>The wrong turn is defined as the last step where a different move saves at least {percent(find.savable)} of replays. The drop to zero is a feature of this world: a service that was broken by a wrong rollback cannot be repaired.</p>
          <Table head={['Steps from the wrong turn', 'Saved', 'Runs']} rows={find.cliff.mean.map((m) => [m.x > 0 ? `+${m.x}` : m.x, percent(m.y), m.runs])} />
        </div>
        <Plot
          title="Chance of still saving the run, by distance from the wrong turn"
          xName="Steps before and after the wrong turn" yName="Replays that saved the run" xTicks={find.cliff.mean.map((m) => m.x)}
          tickX={(x) => (x > 0 ? `+${x}` : String(x))} readX={(x) => (x === 0 ? 'At the wrong turn' : `${Math.abs(x)} step${Math.abs(x) > 1 ? 's' : ''} ${x < 0 ? 'before' : 'after'} it`)}
          faint={find.cliff.single.map((run) => run.map(([x, y]) => ({ x, y })))} labels={false}
          lines={[
            { name: 'saved, on average', tone: 'saved', points: find.cliff.mean.filter((m) => m.x <= 0) },
            { name: 'saved, on average', tone: 'lost', points: find.cliff.mean.filter((m) => m.x > 0), from: { x: 0, y: cliff(0) } },
          ]}
        />
      </article>

      <article>
        <div>
          <h3>The search finds it with {number(s.replays)} replays. Brute force used {number(find.brute)}.</h3>
          <p>It named the same step as brute force in {Math.round(s.right * find.runs)} of {find.runs} runs. Repeated with other random numbers, it is right in {exact(find.again)}.</p>
          <p>Simple methods come close in a world this clear. Halving the run with nine tries per step is right in {percent(method('halving, 9').right)} at the same cost, and the rule “blame the first change” in {percent(method('first change').right)}, though somebody has to know the system to write that rule.</p>
          <p>The gap opens when luck gets a say. In a simulation where 5% of hopeless replays still win, the search is right in {exact(lucky['search, careful beliefs'].right)} if it starts out careful. Halving gets {exact(bestHalving.right)} at the same cost, but only with {bestHalving.tries} tries per step and the right limit, picked with hindsight. With the beliefs tuned for this page’s world the search would fall to {exact(lucky['search, beliefs of our world'].right)}, so other systems should not use those.</p>
          <Table head={['Method', 'Replays', 'Exact', 'Within one step']} rows={[
            ['this search, stopping when 95% sure', number(s.replays), percent(s.right), percent(s.near)],
            ...find.methods.map((m) => [m.name, number(m.replays), percent(m.right), percent(m.near)]),
          ]} />
        </div>
        <Plot
          title="Share of runs where the right step was named, by number of replays"
          xName="Replays used per lost run" yName="Named exactly the right step" xTicks={[4, 8, 16, 32, 64, 128]} log readX={(x) => `After ${x} replays`}
          lines={[
            { name: 'this search', tone: 'saved', points: find.curves.search.map((c) => ({ x: c.replays, y: c.right })) },
            { name: 'spread evenly', tone: 'dark', points: find.curves.even.map((c) => ({ x: c.replays, y: c.right })) },
          ]}
          rules={[{ y: method('first change').right, name: 'blame the first change' }, { y: method('last step').right, name: 'blame the last step' }]}
          dots={find.methods.filter((m) => m.name.startsWith('halving')).map((m, i) => ({ x: m.replays, y: m.right, name: `${i ? '' : 'halving '}×${m.name.match(/\d+/)![0]}` }))}
        />
      </article>

      <article>
        <div>
          <h3>When it says it is sure, it usually is.</h3>
          <p>A tool that blames the wrong step with full confidence is worse than no tool. After every four replays, the claim of the search was compared with brute force. Each point groups the moments when it claimed about the same certainty. Above the dashed line it was right more often than it said.</p>
          <p>Early on, below about 40%, it claims too much. From there on it is more careful than it has to be, and it only stops at 95%. When it claimed {percent(0.9)} or more, it was right {exact(claims.right)} of the time ({number(claims.count)} checks in {find.runs} runs).</p>
          <Table head={['It said', 'It was right', 'Times']} rows={find.calibration.map((c) => [percent(c.said), percent(c.right), number(c.count)])} />
        </div>
        <Plot
          title="How sure the search said it was, and how often it was right"
          xName="How sure it said it was" yName="How often it was right" xTicks={[0, 0.25, 0.5, 0.75, 1]} tickX={percent} diagonal="a perfect match" labels={false}
          readX={(x) => `It said ${percent(x)}`} lines={[{ name: 'right', tone: 'saved', points: find.calibration.map((c) => ({ x: c.said, y: c.right })) }]}
        />
      </article>

      <article>
        <div>
          <h3>What should an agent learn from?</h3>
          <p>Every rule got the same {learn.runs} lost runs and the same training. Only the step that the lessons come from was different. Each dot is one training, tested on 1,000 new incidents of its own.</p>
          <p>The wrong turn teaches best: {exact(turn.mean)} on average, and {percent(turn.each[0])} in the worst of {learn.seeds} trainings. A random step gets {exact(top('random step').mean)}. One step too early gets only {exact(top('step before').mean)}: the move made there was harmless, so training against it teaches the wrong thing. Only the mix of both steps is too close to call.</p>
          {few && <p>That is not because it gives more lessons. A random step often has no better move to offer. With {few.runs} lost runs instead of {learn.runs}, the wrong turn gives about as few lessons, and still gets {exact(few.mean)}.</p>}
          <p>Rereading runs that it won makes this safer. Without it, the worst training ended at {percent(without.each[0])}. And one limit: if the agent always takes its likeliest move instead of drawing one, the choice of step stops mattering. Every rule with lessons then ends above {percent(Math.floor(likeliest * 100) / 100)}.</p>
          <Table
            head={['Lessons from', 'Lessons', 'With won runs', 'Without', 'Worst training', 'Textbook']}
            rows={best.map((r) => [called(r), number(r.lessons), show(rule(r, true)?.mean), show(rule(r, false)?.mean), percent(r.each[0]), percent(r.textbook)])}
          />
        </div>
        <Strip
          title="Success on unseen incidents after learning, one dot per training" xName="Unseen incidents solved after learning" ticks={[0.5, 0.6, 0.7, 0.8, 0.9, 1]}
          line={{ x: learn.before.mean, name: `before learning, ${percent(learn.before.mean)}` }}
          rows={best.map((r) => ({
            name: called(r), mean: r.mean, low: r.low, high: r.high, each: r.each, strong: r.rule === 'wrong turn',
            more: [['Average', exact(r.mean)], ['Worst and best training', `${percent(r.each[0])}, ${percent(r.each.at(-1)!)}`], ['Lessons per training', number(r.lessons)], ['Textbook incidents', percent(r.textbook)]],
          }))}
        />
      </article>
    </section>
  )
}
