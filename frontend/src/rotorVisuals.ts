import type { Vec3 } from './telemetry.ts'

// Visual dimensions only. Keep adjacent swept disks separate on custom layouts.
export function bladeRadius(hubs: Vec3[], templateRadius: number) {
  let radius = templateRadius
  hubs.forEach(([x, y], i) => {
    for (let j = 0; j < i; j++) {
      radius = Math.min(radius, 0.46 * Math.hypot(x - hubs[j][0], y - hubs[j][1]))
    }
  })
  return radius
}

// Phase is estimated between telemetry samples. Browser frame time never drives the rotor.
export function rotorPhaseDelta(previous: number, current: number, elapsed: number, spin: 'cw' | 'ccw') {
  return (spin === 'cw' ? -1 : 1) * (previous + current) / 2 * Math.max(0, elapsed) % (2 * Math.PI)
}

// A two-bladed prop sweeps a full disk in half a revolution during virtual exposure.
export function sweptFraction(radPerSecond: number) {
  const exposureSeconds = 1 / 120
  return Math.min(1, Math.max(0, radPerSecond * exposureSeconds / Math.PI))
}
