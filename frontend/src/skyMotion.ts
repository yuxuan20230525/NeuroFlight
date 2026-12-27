/** Keep positions relative to the viewport and speeds in screen pixels per second. */
export function makeParticle() {
  const angle = Math.random() * 2 * Math.PI
  const speed = 10 + 12 * Math.random()
  return {
    u: Math.random(), v: Math.random(),
    dx: Math.cos(angle) * speed, dy: Math.sin(angle) * speed,
    radius: 1.35 + .9 * Math.random(),
    x: 0, y: 0,
  }
}

export function drift(p: ReturnType<typeof makeParticle>, seconds: number, width: number, height: number) {
  p.u = (1 + p.u + p.dx * seconds / width) % 1
  p.v = (1 + p.v + p.dy * seconds / height) % 1
  p.x = p.u * width
  p.y = p.v * height
}
