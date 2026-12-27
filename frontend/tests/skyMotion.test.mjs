import assert from 'node:assert/strict'
import test from 'node:test'
import { makeParticle, drift } from '../src/skyMotion.ts'

test('particles move without a pointer and have a bounded, nonzero speed', () => {
  const dot = makeParticle()
  const speed = Math.hypot(dot.dx, dot.dy)
  assert.ok(speed >= 10 && speed <= 22)
  dot.u = dot.v = .5
  drift(dot, .5, 1200, 800)
  assert.ok(Math.abs(Math.hypot(dot.x - 600, dot.y - 400) - speed / 2) < 1e-9)
})

test('background motion follows elapsed time across frame rates and wraps at viewport edges', () => {
  const start = { ...makeParticle(), u: .99, v: .01, dx: 16, dy: -12 }
  for (const fps of [15, 24, 30, 60]) {
    const p = {...start}
    for (let i = 0; i < fps; i++) drift(p, 1 / fps, 1000, 800)
    assert.ok(Math.abs(p.x - 6) < 1e-9)
    assert.ok(Math.abs(p.y - 796) < 1e-9)
    drift(p, 0, 500, 400)
    assert.ok(Math.abs(p.x - 3) < 1e-9 && Math.abs(p.y - 398) < 1e-9)
  }
})
