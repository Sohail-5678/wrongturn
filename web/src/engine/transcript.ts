import { SERVICES, VERBS, type Step } from './world'
import { ACT, ALERT, OBS, type Tokenizer } from './tokenizer'

/** Everything the model has read so far, ending with the marker that says "your turn". */
export function prompt(tok: Tokenizer, alert: string, steps: readonly Step[]): number[] {
  const ids = [ALERT, ...tok.encode(alert)]
  for (const [command, reply] of steps) ids.push(ACT, ...tok.encode(command), OBS, ...tok.encode(reply))
  ids.push(ACT)
  return ids
}

/** A run from start to finish, and the places of the agent's own words in it. Tool replies are only read, never judged. */
export function wholeRun(tok: Tokenizer, alert: string, steps: readonly Step[]): { ids: number[]; own: number[] } {
  const ids = [ALERT, ...tok.encode(alert)]
  const own: number[] = []
  for (const [command, reply] of steps) {
    ids.push(ACT)
    for (const word of [...tok.encode(command), OBS]) own.push(ids.push(word) - 1)
    ids.push(...tok.encode(reply))
  }
  return { ids: ids.slice(0, own.at(-1)! + 1), own }
}

/** Services the agent has read about so far. */
export function knownServices(alert: string, steps: readonly Step[]): string[] {
  const words = new Set([alert, ...steps.map((s) => s[1])].join(' ').replaceAll(',', ' ').split(/\s+/))
  return SERVICES.filter((s) => words.has(s))
}

export function possibleMoves(alert: string, steps: readonly Step[]): string[] {
  const names = knownServices(alert, steps)
  return [...VERBS.filter((v) => v !== 'close').flatMap((v) => names.map((n) => `${v} ${n}`)), 'close']
}
