/**
 * Find the step where a run was lost, with as few replays as possible.
 * The same method as src/wrongturn/search.py, which explains the idea in full.
 */
export const BEFORE: [number, number] = [1.2, 0.95]
export const AFTER: [number, number] = [0.05, 50]

export class Search {
  wins: number[]
  losses: number[]
  score: number[]
  constructor(readonly steps: number) {
    this.wins = Array(steps + 1).fill(0)
    this.losses = Array(steps + 1).fill(0)
    this.score = Array(steps + 1).fill(0)
  }

  /** If step `edge` was the last one that could save the run, how likely is a win from `step`? */
  chance(edge: number, step: number): number {
    const [a, b] = step <= edge ? BEFORE : AFTER
    return (a + this.wins[step]) / (a + b + this.wins[step] + this.losses[step])
  }

  record(step: number, win: boolean): void {
    for (let edge = 0; edge <= this.steps; edge++) {
      const p = this.chance(edge, step)
      this.score[edge] += Math.log(win ? p : 1 - p)
    }
    ;(win ? this.wins : this.losses)[step]++
  }

  belief(): number[] {
    const top = Math.max(...this.score)
    const w = this.score.map((s) => Math.exp(s - top))
    const total = w.reduce((a, b) => a + b, 0)
    return w.map((x) => x / total)
  }

  get used(): number {
    return [...this.wins, ...this.losses].reduce((a, b) => a + b, 0)
  }

  /** The most likely answer so far and how likely it is. 0 means: no single step could have saved the run. */
  answer(): { step: number; sure: number } {
    const b = this.belief()
    const sure = Math.max(...b)
    return { step: b.indexOf(sure), sure }
  }

  /** The step whose replay is expected to shrink our uncertainty the most. */
  next(): number {
    const now = this.belief()
    let best = 1
    let least = Infinity
    for (let step = 1; step <= this.steps; step++) {
      const win = now.map((b, edge) => b * this.chance(edge, step))
      const loss = now.map((b, edge) => b - win[edge])
      const p = win.reduce((a, b) => a + b, 0)
      const left = p * entropy(win) + (1 - p) * entropy(loss)
      if (left < least - 1e-12) [best, least] = [step, left]
    }
    return best
  }

  /** Several steps to replay in parallel. Imagine a likely result for each, then pick the next. */
  nextBatch(size: number, random: () => number): number[] {
    const ghost = new Search(this.steps)
    ghost.wins = [...this.wins]
    ghost.losses = [...this.losses]
    ghost.score = [...this.score]
    return Array.from({ length: size }, () => {
      const step = ghost.next()
      const p = ghost.belief().reduce((sum, b, edge) => sum + b * ghost.chance(edge, step), 0)
      ghost.record(step, random() < p)
      return step
    })
  }
}

function entropy(w: number[]): number {
  const total = w.reduce((a, b) => a + b, 0)
  if (total <= 0) return 0
  return -w.reduce((sum, x) => (x > 0 ? sum + (x / total) * Math.log(x / total) : sum), 0)
}
