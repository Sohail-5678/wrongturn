/** One line chart, used for every result on the page. Plain SVG at its real pixel size, so text stays sharp. */
import { useEffect, useRef, useState, type RefObject } from 'react'

export interface Line {
  name: string
  points: { x: number; y: number }[]
  tone: 'saved' | 'lost' | 'dark'
  from?: { x: number; y: number } // where the line starts, if that point belongs to another line
}
interface Props {
  title: string // read out by screen readers
  lines: Line[]
  xTicks: number[]
  xName: string
  yName: string
  log?: boolean // equal space for every doubling
  height?: number
  rules?: { y: number; name: string }[] // dashed reference lines
  dots?: { x: number; y: number; name: string }[] // named below the dot, starting at it
  diagonal?: string // the line where x equals y
  faint?: { x: number; y: number }[][] // single runs behind the average
  labels?: boolean // names at the end of the lines
  readX?: (x: number) => string
  tickX?: (x: number) => string
}

const percent = (y: number) => `${Math.round(y * 100)}%`
const LEVELS = [0, 0.25, 0.5, 0.75, 1]

/** The width of an element in whole pixels, kept up to date. */
export function useWidth(box: RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setWidth(Math.round(e.contentRect.width)))
    watch.observe(box.current!)
    return () => watch.disconnect()
  }, [box])
  return width
}

export function Plot({ title, lines, xTicks, xName, yName, log, height = 400, rules = [], dots = [], diagonal, faint = [], labels = true, readX = String, tickX = String }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const width = useWidth(box)
  const [at, setAt] = useState<number | null>(null)

  const narrow = width < 560
  const side = labels && !narrow ? 172 : 14
  const [left, right, top, bottom] = [46, width - side, 30, height - 44]
  const scale = (x: number) => (log ? Math.log2(x) : x)
  const all = [...lines.flatMap((l) => l.points.map((p) => p.x)), ...dots.map((d) => d.x), ...xTicks]
  const [x0, x1] = [scale(Math.min(...all)), scale(Math.max(...all))]
  const X = (x: number) => left + ((scale(x) - x0) / (x1 - x0)) * (right - left)
  const Y = (y: number) => bottom - y * (bottom - top)
  const stops = [...new Set(lines.flatMap((l) => l.points.map((p) => p.x)))].sort((a, b) => a - b)
  const path = (points: { x: number; y: number }[]) => points.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join('')

  // names at the line ends: pushed apart where they would overlap, and tied to their line by a thin leader
  const ends = labels && !narrow
    ? [...lines.map((l) => ({ name: l.name, tone: l.tone, y: Y(l.points.at(-1)!.y), x: X(l.points.at(-1)!.x) })), ...rules.map((r) => ({ name: r.name, tone: 'rule', y: Y(r.y), x: right }))]
        .sort((a, b) => a.y - b.y).map((e) => ({ ...e, to: e.y }))
    : []
  for (let i = 1; i < ends.length; i++) ends[i].to = Math.max(ends[i].to, ends[i - 1].to + 19)
  const over = ends.length ? ends.at(-1)!.to - bottom - 6 : 0
  if (over > 0) for (let i = ends.length - 1, limit = bottom + 6; i >= 0; i--, limit -= 19) ends[i].to = Math.min(ends[i].to, limit)

  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    const x = e.clientX - e.currentTarget.getBoundingClientRect().left
    setAt(stops.reduce((best, s, i) => (Math.abs(X(s) - x) < Math.abs(X(stops[best]) - x) ? i : best), 0))
  }
  const key = (e: React.KeyboardEvent) => {
    const by = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (!by) return
    e.preventDefault()
    setAt((i) => Math.min(stops.length - 1, Math.max(0, (i ?? -by) + by)))
  }
  const read = at === null ? null : stops[at]
  const rows = read === null ? [] : lines.flatMap((l) => l.points.filter((p) => p.x === read).map((p) => ({ ...p, line: l }))).sort((a, b) => b.y - a.y)

  return (
    <div className="plot" ref={box}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={title} tabIndex={0} onPointerMove={move} onPointerLeave={() => setAt(null)} onKeyDown={key} onBlur={() => setAt(null)}>
          <text className="axis" x={0} y={12}>{yName}</text>
          {LEVELS.map((y) => (
            <g key={y}>
              <line className={y ? 'grid' : 'base'} x1={left} x2={right} y1={Y(y)} y2={Y(y)} />
              <text className="tick" x={left - 10} y={Y(y) + 4.5} textAnchor="end">{percent(y)}</text>
            </g>
          ))}
          {xTicks.map((x) => <text key={x} className="tick" x={X(x)} y={bottom + 21} textAnchor="middle">{tickX(x)}</text>)}
          <text className="axis" x={(left + right) / 2} y={bottom + 41} textAnchor="middle">{xName}</text>
          {diagonal && <><line className="rule" x1={X(0)} x2={X(1)} y1={Y(0)} y2={Y(1)} /><text className="axis" x={X(0.6) + 8} y={Y(0.6) + 18}>{diagonal}</text></>}
          {rules.map((r) => <line key={r.name} className="rule" x1={left} x2={right} y1={Y(r.y)} y2={Y(r.y)} />)}
          {faint.map((f, i) => <path key={i} className="faint" d={path(f)} />)}
          {read !== null && <line className="cross" x1={X(read)} x2={X(read)} y1={top} y2={bottom} />}
          {lines.map((l) => <path key={l.name + l.tone} className={`line ${l.tone}`} d={path(l.from ? [l.from, ...l.points] : l.points)} />)}
          {dots.map((d) => <g key={d.name}><circle className="dot" cx={X(d.x)} cy={Y(d.y)} r={5} /><text className="axis" x={X(d.x) - 6} y={Y(d.y) + 22}>{d.name}</text></g>)}
          {rows.map((r) => <circle key={r.line.name} className={`end ${r.line.tone}`} cx={X(r.x)} cy={Y(r.y)} r={5} />)}
          {read === null && lines.map((l) => <circle key={l.name + l.tone} className={`end ${l.tone}`} cx={X(l.points.at(-1)!.x)} cy={Y(l.points.at(-1)!.y)} r={4.5} />)}
          {ends.map((e) => (
            <g key={e.name}>
              {Math.abs(e.to - e.y) > 3 && <path className="leader" d={`M${e.x + 7} ${e.y}L${right + 14} ${e.to}`} />}
              <text className={`name ${e.tone}`} x={right + 18} y={e.to + 5}>{e.name}</text>
            </g>
          ))}
        </svg>
      )}
      {read !== null && rows.length > 0 && (
        <div className="tip" style={{ left: Math.min(X(read) + 14, width - 236), top: top + 4 }}>
          <p>{readX(read)}</p>
          {rows.map((r) => <p key={r.line.name}><i className={r.line.tone} /><b>{percent(r.y)}</b> {r.line.name}</p>)}
        </div>
      )}
      {labels && narrow && width > 0 && lines.length + rules.length > 1 && <ul className="legend">{[...lines, ...rules.map((r) => ({ name: r.name, tone: 'rule' }))].map((l) => <li key={l.name}><i className={l.tone} />{l.name}</li>)}</ul>}
    </div>
  )
}

/** The same numbers as a table, for screen readers and for anyone who wants to check. */
export function Table({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <details className="numbers">
      <summary>Show the numbers</summary>
      <div><table>
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.map((r) => <tr key={r.join()}>{r.map((x, i) => (i ? <td key={i}>{x}</td> : <th key={i} scope="row">{x}</th>))}</tr>)}</tbody>
      </table></div>
    </details>
  )
}
