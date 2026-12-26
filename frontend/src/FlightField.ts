import * as THREE from 'three'
import { sceneColors } from './sceneColors.ts'
import type { PolicyFrame } from './telemetry.ts'

// One textured surface at the simulator's z = 0. All markings are in metres.
export function flightField() {
  const span = 8
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 2048
  const ctx = canvas.getContext('2d')!
  const scale = canvas.width / span
  ctx.translate(canvas.width / 2, canvas.height / 2)
  ctx.scale(scale, -scale)
  const gradient = ctx.createRadialGradient(0, 0, 0, 0, 0, span / 2)
  gradient.addColorStop(0, '#F3F3F7')
  gradient.addColorStop(.72, '#EBEBF2')
  gradient.addColorStop(1, '#E6E6EF')
  ctx.fillStyle = gradient
  ctx.fillRect(-4, -4, span, span)

  function line(x: number, y: number, u: number, v: number, color: string, width: number) {
    ctx.beginPath()
    ctx.moveTo(x, y)
    ctx.lineTo(u, v)
    ctx.strokeStyle = color
    ctx.lineWidth = width
    ctx.stroke()
  }
  for (let i = -16; i <= 16; i++) {
    const d = i / 4
    const color = i % 4 ? '#72799031' : '#656F8B64'
    const width = i % 4 ? .004 : .007
    line(-4, d, 4, d, color, width)
    line(d, -4, d, 4, color, width)
  }
  for (let i = -3; i <= 3; i++) {
    for (let j = -3; j <= 3; j++) {
      line(i - .043, j, i + .043, j, '#6C749093', .008)
      line(i, j - .043, i, j + .043, '#6C749093', .008)
    }
  }
  // Origin reference pad. It has no collision geometry or relationship to the policy target.
  function circle(radius: number, color: string, width: number) {
    ctx.beginPath()
    ctx.arc(0, 0, radius, 0, 2 * Math.PI)
    ctx.lineWidth = width
    ctx.strokeStyle = color
    ctx.stroke()
  }
  circle(.49, '#9C90B4', .009)
  ctx.fillStyle = '#DFDAEC'
  ctx.fill()
  circle(.405, '#83739E', .016)
  for (let i = 0; i < 48; i++) {
    line(i % 12 ? .446 : .42, 0, .477, 0, i % 12 ? '#A098AE' : '#77678D', i % 12 ? .009 : .044)
    ctx.rotate(Math.PI / 24)
  }
  for (const sign of [-1, 1]) line(.12*sign, -.17, .12*sign, .17, '#76648E', .061)
  line(-.12, 0, .12, 0, '#76648E', .05)
  for (let side = 0; side < 4; side++) {
    for (let i = -29; i < 30; i++) {
      line(i / 10, -2.98, i / 10, i % 5 ? -2.95 : -2.9, '#9398AE', .009)
    }
    line(-3,-3,-2.75,-3,'#6D7693',.024)
    line(-3,-3,-3,-2.75,'#6D7693',.024)
    ctx.rotate(Math.PI / 2)
  }
  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.anisotropy = 4
  const field = new THREE.Mesh(new THREE.PlaneGeometry(span, span),
    new THREE.MeshStandardMaterial({ map: texture, roughness: 1 }))
  field.receiveShadow = true
  const surround = new THREE.Mesh(new THREE.PlaneGeometry(100, 100),
    new THREE.MeshStandardMaterial({ color: 0xE6E6EF, roughness: 1 }))
  surround.position.z = -.004
  const ground = new THREE.Group()
  ground.add(field, surround)
  return ground
}

export function targetMarker() {
  const goal = new THREE.Group()
  const ink = new THREE.MeshBasicMaterial({
    color: sceneColors.reference, side: THREE.DoubleSide, depthWrite: false, transparent: true, opacity: .96, toneMapped: false,
  })
  for (let i = 0; i < 4; i++) {
    const angle = i * Math.PI / 2
    const arc = new THREE.Mesh(new THREE.RingGeometry(.389, .396, 28, 1, angle + .17, Math.PI / 2 - .34), ink)
    goal.add(arc)
    if (i) {
      const tick = new THREE.Mesh(new THREE.PlaneGeometry(.045, .009), ink)
      tick.rotation.z = angle
      tick.position.set(.39 * Math.cos(angle), .39 * Math.sin(angle), 0)
      goal.add(tick)
    }
  }
  const arrow = new THREE.Shape()
  arrow.moveTo(.455, 0)
  arrow.lineTo(.365, .056)
  arrow.lineTo(.394, 0)
  arrow.lineTo(.365, -.056)
  arrow.closePath()
  goal.add(new THREE.Mesh(new THREE.ShapeGeometry(arrow), ink))
  goal.add(new THREE.Mesh(new THREE.RingGeometry(.014, .022, 36), ink))
  return goal
}

type TrackingFrame = NonNullable<PolicyFrame['tracking']>

export function spaceGates(tracking?: TrackingFrame) {
  const group = new THREE.Group()
  const radius = tracking?.gate_radius_m ?? 0
  const planes = tracking?.gate_planes ?? []
  const portal = planes.length > 0 ? new THREE.RingGeometry(radius * .92, radius, 48) : null
  const outward = new THREE.Vector3(0, 0, 1)
  const normal = new THREE.Vector3()
  const rings = portal ? planes.map(({ center_m, normal: worldNormal }) => {
    const ring = new THREE.Mesh(portal, new THREE.MeshBasicMaterial({
      side: THREE.DoubleSide, transparent: true, depthWrite: false, toneMapped: false,
    }))
    ring.position.fromArray(center_m)
    ring.quaternion.setFromUnitVectors(outward, normal.fromArray(worldNormal).normalize())
    group.add(ring)
    return ring
  }) : []
  function markPassed(passed: number) {
    rings.forEach(({ material }, index) => {
      const color = index < passed ? sceneColors.gateCleared : index === passed ? sceneColors.reference : sceneColors.gate
      material.color.set(color)
      material.opacity = index < passed ? .39 : index === passed ? .96 : .69
    })
  }
  markPassed(tracking?.crossed_gates ?? 0)
  return { group, markPassed }
}
