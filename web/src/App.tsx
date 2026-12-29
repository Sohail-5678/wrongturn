import { useEffect, useState } from 'react'
import type { Lab } from './engine/lab'
import { How } from './ui/How'
import { Learn, type Trained } from './ui/Learn'
import { Results } from './ui/Results'
import { Run } from './ui/Run'

const REPO = 'https://github.com/Sohail-5678/wrongturn'

export function App() {
  const [lab, setLab] = useState<Lab | null>(null)
  const [trained, setTrained] = useState<Trained | null>(null)
  const [again, setAgain] = useState(0)
  const [busy, setBusy] = useState<'search' | 'learning' | null>(null) // both parts share one engine, so they take turns
  useEffect(() => { // the browser looked for the part named in the address before it was there
    if (location.hash.length > 1) document.getElementById(location.hash.slice(1))?.scrollIntoView({ behavior: 'instant' })
  }, [])
  return (
    <>
      <Header />
      <main>
        <Run onReady={setLab} trained={trained} again={again} waiting={busy === 'learning'} onSearch={(on) => setBusy(on ? 'search' : null)} />
        <Learn lab={lab} waiting={busy === 'search'} onWork={(on) => setBusy(on ? 'learning' : null)} onTrained={setTrained} onPlay={() => {
          document.getElementById('run')!.scrollIntoView()
          setAgain((n) => n + 1)
        }} />
        <Results />
        <How weights={lab?.pool.weights ?? 0} repo={REPO} />
      </main>
    </>
  )
}

/** The clock starts with the first alert of the night and reaches morning at the end of the page. */
function Header() {
  const [clock, setClock] = useState('02:14')
  const [sky, setSky] = useState<'night' | 'dawn' | 'sunrise' | 'day'>('night') // what is behind the header right now
  useEffect(() => {
    const read = () => {
      const length = document.documentElement.scrollHeight - innerHeight
      const m = Math.round(134 + (length > 0 ? Math.min(1, scrollY / length) : 0) * 268)
      setClock(`${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`)
      const { top, bottom, height } = document.querySelector('.dawn')!.getBoundingClientRect()
      setSky(bottom < 60 ? 'day' : top + height / 2 < 30 ? 'sunrise' : top < 30 ? 'dawn' : 'night')
    }
    read()
    addEventListener('scroll', read, { passive: true })
    return () => removeEventListener('scroll', read)
  }, [])
  return (
    <header data-sky={sky}>
      <a className="logo" href="#run">WrongTurn</a>
      <time>{clock}</time>
      <nav>
        <a href="#learn">Learning</a>
        <a href="#results">Results</a>
        <a href="#how">How it works</a>
        <a href={REPO}>Code</a>
      </nav>
    </header>
  )
}
