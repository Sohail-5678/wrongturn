/**
 * Night Shift, the on-call world. A line-by-line twin of src/wrongturn/world.py.
 * test/parity.test.ts checks that both give the same replies to the same commands.
 */
import { Rng } from './rng'

export const MAX_STEPS = 10
export type World = 'textbook' | 'tonight'
export type Step = readonly [command: string, reply: string]
export type Outcome = 'resolved' | 'not resolved' | 'out of time'

export const SERVICES = [
  'gateway', 'checkout', 'cart', 'payments', 'search', 'catalog', 'auth', 'profile', 'shipping',
  'ledger', 'inventory', 'pricing', 'notify', 'media', 'orders', 'billing', 'reviews', 'users',
]

export const LOOK = ['check', 'logs', 'deps', 'deploys']
export const CHANGE = ['rollback', 'restart', 'scale', 'renew']
export const FINISH = ['page', 'close']
export const VERBS = [...LOOK, ...CHANGE, ...FINISH]

export type Fault = 'deploy' | 'leak' | 'spike' | 'cert' | 'outside'
export const FIX: Record<Fault, string> = { deploy: 'rollback', leak: 'restart', spike: 'scale', cert: 'renew', outside: 'page' }
const FAULTS = Object.keys(FIX) as Fault[]

const ROOT_LOGS: Record<Fault, string[]> = {
  deploy: ['type error in handler', 'unknown column in query', 'null pointer in handler'],
  leak: ['out of memory', 'heap full, out of memory'],
  spike: ['queue full', 'queue full, dropping requests'],
  cert: ['certificate expired', 'handshake failed, certificate expired'],
  outside: ['stripe returned 503', 's3 not reachable', 'twilio returned 503'],
}
const VAGUE_ROOT = ['requests failing', 'slow, requests failing']
const NAMED_CALL = ['timeout calling {}', '{} not answering']
const VAGUE_CALL = ['a call is timing out', 'slow, a call is timing out']

export interface Service {
  name: string
  calls: string[]
  err: number
  cpu: number
  mem: number
  version: number
  deployed: string
  log: string
}

export interface Incident {
  seed: number
  world: World
  clock: string
  entry: string
  root: string
  fault: Fault
  path: string[]
  services: Map<string, Service>
  decoys: string[] // innocent services that were deployed just now
  safe: string[] // services whose last release can be undone without damage
  alert: string
}

const service = (name: string, calls: string[]): Service => ({ name, calls, err: 0, cpu: 0, mem: 0, version: 0, deployed: '', log: 'no errors' })

function clock(minutes: number): string {
  const m = ((minutes % 1440) + 1440) % 1440
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`
}

export function makeIncident(seed: number, world: World = 'tonight'): Incident {
  const r = new Rng(seed * 2 + (world === 'tonight' ? 1 : 0))
  const names = r.shuffle([...SERVICES])
  const start = r.between(5, 5 * 60 + 54)

  const hops = [0, 1, 1, 1, 1, 2, 2, 2, 2, 2][r.below(10)]
  const path = names.slice(0, hops + 1)
  const spare = names.slice(hops + 1)
  const fault = FAULTS[r.below(FAULTS.length)]
  const root = path[path.length - 1]

  const services = new Map<string, Service>()
  path.forEach((name, i) => {
    const calls = i + 1 < path.length ? [path[i + 1]] : []
    if (i + 1 < path.length || r.chance(35)) calls.push(spare.pop()!)
    services.set(name, service(name, r.shuffle(calls)))
  })
  for (const s of [...services.values()]) {
    for (const c of s.calls) if (!services.has(c)) services.set(c, service(c, []))
  }

  const baseErr = r.between(18, 48)
  for (const s of services.values()) {
    s.cpu = r.between(20, 60)
    s.mem = r.between(30, 65)
    s.version = r.between(20, 398)
    s.deployed = `${r.between(2, 9)} days ago`
    if (!path.includes(s.name)) {
      if (world === 'tonight' && r.chance(60)) s.err = r.between(1, 4)
      continue
    }
    s.err = baseErr + r.between(0, 6)
    if (s.name !== root) {
      const child = path[path.indexOf(s.name) + 1]
      // Python picks the sentence after the coin flip, so the order of the draws matters here.
      s.log = r.chance(70) ? r.pick(NAMED_CALL).replace('{}', child) : r.pick(VAGUE_CALL)
    }
  }

  const bad = services.get(root)!
  if (fault === 'leak') bad.mem = r.between(94, 99)
  if (fault === 'spike') bad.cpu = r.between(94, 99)
  if (fault === 'deploy') bad.deployed = `at ${clock(start - r.between(2, 9))}`
  const canBeVague = fault === 'deploy' || fault === 'leak' || fault === 'spike'
  bad.log = canBeVague && r.chance(30) ? r.pick(VAGUE_ROOT) : r.pick(ROOT_LOGS[fault])

  const decoys: string[] = []
  const safe = fault === 'deploy' ? [root] : []
  if (world === 'tonight') {
    for (const name of path) {
      if (name === root && fault === 'deploy') continue
      if (r.chance(80)) {
        const minutes = r.chance(50) ? -r.between(2, 9) : r.between(2, 9)
        services.get(name)!.deployed = `at ${clock(start + minutes)}`
        decoys.push(name)
        if (r.chance(40)) safe.push(name)
      }
    }
  }
  const entry = path[0]
  const at = clock(start)
  return { seed, world, clock: at, entry, root, fault, path, services, decoys, safe, alert: `${at} ${entry} err ${services.get(entry)!.err}%` }
}

/** One attempt at one incident. All state is rebuilt from the list of commands. */
export class Run {
  fixed = false
  undone: string[] = [] // services that were rolled back
  wiped: string[] = []
  steps = 0
  outcome: Outcome | null = null
  constructor(readonly inc: Incident) {}

  get success(): boolean {
    return this.outcome === 'resolved'
  }

  /** Services that broke because a good release was undone. Nothing can repair that before morning. */
  get harmed(): string[] {
    return this.undone.filter((n) => !this.inc.safe.includes(n))
  }

  err(name: string): number {
    const now = this.fixed && this.inc.path.includes(name) ? 0 : this.inc.services.get(name)!.err
    return this.harmed.includes(name) ? Math.max(14, now) : now
  }

  act(command: string): string {
    if (this.outcome) throw new Error('this run is over')
    this.steps++
    const reply = this.reply(command)
    if (this.outcome === null && this.steps >= MAX_STEPS) this.outcome = 'out of time'
    return reply
  }

  private reply(command: string): string {
    const text = command.trim()
    const cut = text.indexOf(' ')
    const verb = cut < 0 ? text : text.slice(0, cut)
    const name = cut < 0 ? '' : text.slice(cut + 1)
    const { inc } = this
    if (verb === 'close' && !name) {
      const broken = [...inc.services.keys()].find((n) => this.harmed.includes(n) || (inc.path.includes(n) && !this.fixed))
      this.outcome = broken ? 'not resolved' : 'resolved'
      return broken ? `not resolved, ${broken} err ${this.err(broken)}%` : 'resolved'
    }
    if (!VERBS.includes(verb) || verb === 'close') return 'unknown command'
    const s = inc.services.get(name)
    if (!s) return 'no such service'

    if (verb === 'check') return `err ${this.err(name)}% cpu ${s.cpu}% mem ${s.mem}%`
    if (verb === 'deps') return `calls ${s.calls.join(' ') || 'nothing'}`
    if (verb === 'deploys') return `v${s.version - (this.undone.includes(name) ? 1 : 0)} ${s.deployed}`
    if (verb === 'logs') {
      if (this.wiped.includes(name)) return 'no logs since restart'
      if (this.harmed.includes(name) && (this.fixed || !inc.path.includes(name))) return 'unknown column in query'
      return this.fixed ? 'no errors' : s.log
    }

    const guilty = name === inc.root && FIX[inc.fault] === verb
    if (verb === 'page') {
      this.outcome = guilty && !this.harmed.length ? 'resolved' : 'not resolved'
      return this.success ? 'human took over, resolved' : 'human says it is ours, not resolved'
    }
    if (guilty) this.fixed = true
    if (verb === 'rollback') {
      if (!this.undone.includes(name)) this.undone.push(name)
      return `now on v${s.version - 1}, err ${this.err(name)}%`
    }
    if (verb === 'restart') {
      if (!this.wiped.includes(name)) this.wiped.push(name)
      return `restarted, err ${this.err(name)}%`
    }
    if (verb === 'scale') return `12 copies, err ${this.err(name)}%`
    return `${guilty ? 'new certificate' : 'certificate was fine'}, err ${this.err(name)}%`
  }
}

export function replay(inc: Incident, commands: readonly string[]): Run {
  const run = new Run(inc)
  for (const c of commands) run.act(c)
  return run
}
