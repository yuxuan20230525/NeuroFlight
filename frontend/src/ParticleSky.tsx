import { useEffect, useRef, useState } from 'react'
import { drift, makeParticle } from './skyMotion.ts'

type Point = { x: number; y: number }
const reducedMotion = '(prefers-reduced-motion: reduce)'

export function ParticleSky() {
  const [reduced, setReduced] = useState(() => matchMedia(reducedMotion).matches)
  useEffect(() => {
    const query = matchMedia(reducedMotion)
    const sync = () => setReduced(query.matches)
    query.addEventListener('change', sync)
    sync()
    return () => query.removeEventListener('change', sync)
  }, [])
  return reduced ? null : <SkyCanvas />
}

function SkyCanvas() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const nodes = Array.from({ length: 156 }, makeParticle)
    const trail: (Point & { time: number })[] = []
    let width = 0, height = 0, count = 0, frame = 0, previous = 0

    function resize() {
      // The canvas covers the viewport even when the UI is zoomed or scrolled.
      width = Math.max(1, window.innerWidth)
      height = Math.max(1, window.innerHeight)
      const ratio = Math.min(window.devicePixelRatio, 2, Math.sqrt(4_000_000 / (width * height)))
      canvas.width = Math.round(width * ratio)
      canvas.height = Math.round(height * ratio)
      ctx!.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0)
      count = Math.min(nodes.length, Math.round(width * height / 12800) + 16)
      trail.length = 0
    }
    function move(e: PointerEvent) {
      if (e.pointerType === 'touch') return
      trail.push({ x: e.clientX, y: e.clientY, time: performance.now() })
      if (trail.length > 28) trail.shift()
    }
    function line(a: Point, b: Point, alpha: number) {
      ctx!.globalAlpha = alpha
      ctx!.beginPath()
      ctx!.moveTo(a.x, a.y)
      ctx!.lineTo(b.x, b.y)
      ctx!.stroke()
    }

    const paint = (now: number) => {
      frame = requestAnimationFrame(paint)
      if (now - previous < 1000 / 30) return
      const seconds = previous ? Math.min(.1, (now - previous) / 1000) : 0
      previous = now
      while (trail.length && now - trail[0].time > 550) trail.shift()
      const pointer = trail.at(-1)
      const fade = pointer ? Math.max(0, 1 - (now - pointer.time) / 550) : 0
      ctx.clearRect(0, 0, width, height)
      ctx.lineWidth = .9
      for (let i = 0; i < count; i++) {
        const p = nodes[i]
        drift(p, seconds, width, height)
        if (pointer) {
          const dx = pointer.x - p.x, dy = pointer.y - p.y
          const strength = Math.max(0, 1 - Math.hypot(dx, dy) / 184) * fade
          if (strength > 0) {
            p.x += dx * strength * .38
            p.y += dy * strength * .38
            ctx.strokeStyle = '#7566fc'
            line(p, pointer, .62 * strength)
          }
        }
        ctx.strokeStyle = '#399ef9'
        for (let j = 0; j < i; j++) {
          const q = nodes[j]
          const dx = q.x - p.x, dy = q.y - p.y
          const squared = dx * dx + dy * dy
          if (squared < 155 ** 2) line(p, q, .3 * (1 - Math.sqrt(squared) / 155))
        }
        ctx.globalAlpha = .64
        ctx.fillStyle = i % 5 === 0 ? '#8a78fa' : i % 2 === 0 ? '#419aff' : '#30bfee'
        ctx.beginPath()
        ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2)
        ctx.fill()
      }
      if (pointer) {
        const glow = ctx.createRadialGradient(pointer.x, pointer.y, 0, pointer.x, pointer.y, 104)
        glow.addColorStop(0, 'rgba(114,92,255,.16)')
        glow.addColorStop(1, 'rgba(80,173,255,0)')
        ctx.globalAlpha = fade
        ctx.fillStyle = glow
        ctx.fillRect(pointer.x - 104, pointer.y - 104, 208, 208)
        ctx.strokeStyle = '#5b6cf7'
        for (let i = 1; i < trail.length; i++) line(trail[i-1], trail[i], .64 * (1 - (now - trail[i].time) / 550))
      }
    }
    function visibility() {
      cancelAnimationFrame(frame)
      previous = 0
      trail.length = 0
      if (!document.hidden) frame = requestAnimationFrame(paint)
    }
    resize()
    visibility()
    document.addEventListener('visibilitychange', visibility)
    window.addEventListener('resize', resize)
    window.addEventListener('pointermove', move, { passive: true })
    return () => {
      cancelAnimationFrame(frame)
      document.removeEventListener('visibilitychange', visibility)
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointermove', move)
    }
  }, [])
  return <canvas className="particle-sky" ref={ref} aria-hidden="true" />
}
