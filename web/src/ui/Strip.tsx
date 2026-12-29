/** One row per group and one dot per training, so that the spread is as visible as the average. */
import { useRef, useState } from 'react'
import { useWidth } from './Plot'

export interface Row {
  name: string
  mean: number
  low: number // the true average is between low and high with 95% certainty
  high: number
  each: number[]
  strong?: boolean
  more: [string, string][] // shown when the row is touched
}

const percent = (x: number) => `${Math.round(x * 100)}%`

export function Strip({ title, xName, rows, ticks, line }: { title: string; xName: string; rows: Row[]; ticks: number[]; line: { x: number; name: string } }) {
  const box = useRef<HTMLDivElement>(null)
  const width = useWidth(box)
  const [at, setAt] = useState<number | null>(null)

  const narrow = width < 560
  const pitch = narrow ? 62 : 46
  const [left, right, top] = [narrow ? 6 : 196, width - 58, 34]
  const bottom = top + rows.length * pitch
  const [first, last] = [ticks[0], ticks.at(-1)!]
  const X = (x: number) => left + ((Math.min(last, Math.max(first, x)) - first) / (last - first)) * (right - left)
  const middle = (i: number) => top + i * pitch + (narrow ? 38 : pitch / 2)

  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    const row = Math.floor((e.clientY - e.currentTarget.getBoundingClientRect().top - top) / pitch)
    setAt(row >= 0 && row < rows.length ? row : null)
  }
  const key = (e: React.KeyboardEvent) => {
    const by = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0
    if (!by) return
    e.preventDefault()
    setAt((i) => Math.min(rows.length - 1, Math.max(0, (i ?? -by) + by)))
  }
  const row = at === null ? null : rows[at]

  return (
    <div className="plot strip" ref={box}>
      {width > 0 && (
        <svg width={width} height={bottom + 46} role="img" aria-label={title} tabIndex={0} onPointerMove={move} onPointerLeave={() => setAt(null)} onKeyDown={key} onBlur={() => setAt(null)}>
          {at !== null && <rect className="band" x={0} y={top + at * pitch} width={width} height={pitch} rx={6} />}
          {ticks.map((x) => (
            <g key={x}>
              <line className="grid" x1={X(x)} x2={X(x)} y1={top} y2={bottom} />
              <text className="tick" x={X(x)} y={bottom + 20} textAnchor="middle">{percent(x)}</text>
            </g>
          ))}
          <text className="axis" x={(left + right) / 2} y={bottom + 41} textAnchor="middle">{xName}</text>
          <line className="rule" x1={X(line.x)} x2={X(line.x)} y1={top - 8} y2={bottom} />
          <text className="axis" x={X(line.x)} y={top - 16} textAnchor={narrow ? 'start' : 'middle'}>{line.name}</text>
          {rows.map((r, i) => (
            <g key={r.name} className={`${r.strong ? 'strong' : ''} ${at === i ? 'on' : ''}`}>
              <text className="name" x={narrow ? 0 : left - 16} y={narrow ? middle(i) - 18 : middle(i) + 5} textAnchor={narrow ? 'start' : 'end'}>{r.name}</text>
              <rect className="range" x={X(r.low)} y={middle(i) - 13} width={X(r.high) - X(r.low)} height={26} rx={4} />
              {r.each.map((x, j) => <circle key={j} className="one" cx={X(x)} cy={middle(i) + ((j % 3) - 1) * 6} r={4} />)}
              <line className="mean" x1={X(r.mean)} x2={X(r.mean)} y1={middle(i) - 13} y2={middle(i) + 13} />
              <text className="value" x={width} y={middle(i) + 5} textAnchor="end">{(r.mean * 100).toFixed(1)}%</text>
            </g>
          ))}
        </svg>
      )}
      {row && (
        <div className="tip" style={{ left: Math.max(0, Math.min(left + 10, width - 270)), top: middle(at!) + 20 }}>
          <p><b>{row.name}</b></p>
          {row.more.map(([what, value]) => <p key={what}>{what}: <b>{value}</b></p>)}
        </div>
      )}
    </div>
  )
}
