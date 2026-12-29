/** Turns what happened into plain sentences. This is the only place that looks at the hidden answer. */
import { FIX, makeIncident, replay, type Incident, type Outcome, type Step } from '../engine/world'

const CAUSE: Record<Incident['fault'], (name: string) => string> = {
  deploy: (n) => `a bad release of ${n}`,
  leak: (n) => `a memory leak in ${n}`,
  spike: (n) => `${n} being out of capacity`,
  cert: (n) => `an expired certificate on ${n}`,
  outside: (n) => `an outside provider that ${n} depends on`,
}

export const cause = (inc: Incident) => CAUSE[inc.fault](inc.root)

/** Why the run ended the way it did. */
export function ending(inc: Incident, steps: readonly Step[], outcome: Outcome): string {
  const end = replay(inc, steps.map((s) => s[0]))
  const last = steps[steps.length - 1]?.[0] ?? ''
  if (outcome === 'resolved') return 'Every service is healthy again.'
  const broken = [...inc.services.keys()].find((n) => end.harmed.includes(n) || (inc.path.includes(n) && !end.fixed))
  if (outcome === 'out of time') return `It ran out of steps. The cause was ${cause(inc)}.`
  if (last.startsWith('page')) return end.fixed || FIX[inc.fault] !== 'page' ? `It woke up a human for a problem it could have fixed.` : `It called for help, but it had already broken ${end.harmed[0] ?? broken}.`
  if (end.fixed) return `It found the cause, fixed it and closed the incident. But ${broken} still fails ${end.err(broken!)}% of requests.`
  return `It closed the incident while ${broken} was still failing ${end.err(broken!)}% of requests.`
}

/** What the wrong turn did, in one sentence. */
export function damage(inc: Incident, steps: readonly Step[], at: number): string {
  const before = replay(inc, steps.slice(0, at - 1).map((s) => s[0]))
  const command = steps[at - 1][0]
  const [verb, name = ''] = command.split(' ')
  const harmedBefore = before.harmed.length
  before.act(command)
  if (before.harmed.length > harmedBefore) return `That release was healthy. Undoing it broke ${name}, and nothing later could repair that.`
  if (verb === 'page') return 'That ended the run: a human was called for the wrong service.'
  if (verb === 'close') return 'That ended the run too early.'
  if (verb === 'restart') return `The restart wiped the logs of ${name}, and with them the best clue.`
  return 'After this step there was no longer enough time or evidence to finish.'
}

export const incidentOf = makeIncident
