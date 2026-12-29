import { useEffect, useRef } from 'react'

/** A small canvas that is drawn again whenever its numbers change. */
export function Live({ draw, label }: { draw: (c: CanvasRenderingContext2D, width: number, height: number) => void; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    const paint = () => {
      const scale = Math.min(2, devicePixelRatio || 1)
      const { clientWidth: w, clientHeight: h } = canvas
      canvas.width = Math.round(w * scale)
      canvas.height = Math.round(h * scale)
      const c = canvas.getContext('2d')!
      c.scale(scale, scale)
      draw(c, w, h)
    }
    paint()
    addEventListener('resize', paint)
    return () => removeEventListener('resize', paint)
  })
  return <canvas ref={ref} role="img" aria-label={label} />
}
