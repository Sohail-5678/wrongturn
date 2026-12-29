/** Byte pair encoding, the same as src/wrongturn/tokenizer.py. The merges come from training. */
export const SPECIAL = ['<pad>', '<alert>', '<act>', '<obs>', '<end>']
export const ALERT = 1
export const ACT = 2
export const OBS = 3
export const END = 4

const WORDS = / ?[a-z]+| ?[0-9]|[^a-z0-9]/g

export interface Vocabulary {
  alphabet: string[]
  merges: [string, string][]
}

export class Tokenizer {
  readonly vocab: string[]
  private ids = new Map<string, number>()
  private rank = new Map<string, number>()
  private cache = new Map<string, number[]>()

  constructor(v: Vocabulary) {
    this.vocab = [...SPECIAL, ...v.alphabet, ...v.merges.map(([a, b]) => a + b)]
    this.vocab.forEach((t, i) => this.ids.set(t, i))
    v.merges.forEach(([a, b], i) => this.rank.set(`${a}\u0000${b}`, i))
  }

  private word(w: string): number[] {
    const known = this.cache.get(w)
    if (known) return known
    let parts = [...w]
    while (parts.length > 1 && !/[0-9]$/.test(w)) {
      let best = Infinity
      let at = -1
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = this.rank.get(`${parts[i]}\u0000${parts[i + 1]}`) ?? Infinity
        if (r < best) [best, at] = [r, i]
      }
      if (at < 0) break
      const [a, b] = [parts[at], parts[at + 1]]
      const next: string[] = []
      for (let i = 0; i < parts.length; i++) {
        if (parts[i] === a && parts[i + 1] === b) {
          next.push(a + b)
          i++
        } else next.push(parts[i])
      }
      parts = next
    }
    const ids = parts.flatMap((p) => this.ids.get(p) ?? [])
    this.cache.set(w, ids)
    return ids
  }

  encode(text: string): number[] {
    return (` ${text}`.match(WORDS) ?? []).flatMap((w) => this.word(w))
  }

  decode(ids: readonly number[]): string {
    return ids.filter((i) => i >= SPECIAL.length).map((i) => this.vocab[i]).join('').trim()
  }
}
