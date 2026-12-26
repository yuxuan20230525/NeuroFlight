import * as THREE from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import type { Snapshot, Vec3 } from './telemetry.ts'
import { bladeRadius, rotorPhaseDelta, sweptFraction } from './rotorVisuals.ts'
import { sceneColors } from './sceneColors.ts'

const X500_ROTORS: Vec3[] = [[0.174, -0.174, 0.06], [-0.174, 0.174, 0.06], [0.174, 0.174, 0.06], [-0.174, -0.174, 0.06]]
const GENERIC_ROTORS: Vec3[] = [[0.14, 0.14, 0.06], [0.14, -0.14, 0.06], [-0.14, -0.14, 0.06], [-0.14, 0.14, 0.06]]

function plate(length: number, width: number, height: number) {
  const x = length / 2, y = width / 2, c = Math.min(x, y) * 0.28
  const shape = new THREE.Shape()
  shape.moveTo(-x, -y + c)
  for (const [u, v] of [[-x+c,-y],[x-c,-y],[x,-y+c],[x,y-c],[x-c,y],[-x+c,y],[-x,y-c]]) shape.lineTo(u, v)
  shape.closePath()
  const bevel = Math.min(height / 3, 0.003)
  return new THREE.ExtrudeGeometry(shape, {
    depth: height - bevel * 2, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 2,
  }).translate(0, 0, bevel - height / 2)
}

function propeller(radius: number, spin: 'cw' | 'ccw') {
  const hub = new THREE.Group()
  const foil = new THREE.Shape()
  foil.moveTo(0, -0.044)
  foil.bezierCurveTo(0.35, -0.06, 0.54, -0.14, 0.97, -0.055)
  foil.quadraticCurveTo(1, 0.03, 0.94, 0.042)
  foil.bezierCurveTo(0.68, 0.13, 0.36, 0.115, 0, 0.044)
  const vane = new THREE.ShapeGeometry(foil).scale(radius, spin === 'cw' ? radius : -radius, 1)
  const surface = (color: number) => new THREE.MeshBasicMaterial({
    color, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
  })
  const blade = surface(0x3d4251), edge = surface(0x8a6ab2)
  const disk = surface(0x64728d), tip = surface(0x695b91)
  const band = new THREE.RingGeometry(0.84 * radius, 0.9 * radius, 8, 1, -0.065, 0.125)
  for (const phase of [0, Math.PI]) {
    const half = new THREE.Mesh(vane, blade)
    const stripe = new THREE.Mesh(band, edge)
    half.rotation.z = stripe.rotation.z = phase
    stripe.renderOrder = 2
    hub.add(half, stripe)
  }
  hub.add(new THREE.Mesh(new THREE.RingGeometry(radius * .14, radius, 64), disk),
    new THREE.Mesh(new THREE.RingGeometry(radius * .97, radius, 64), tip))
  function update(current: number, previous: number, elapsed: number) {
    hub.rotation.z += rotorPhaseDelta(previous, current, elapsed, spin)
    const swept = sweptFraction(current)
    disk.opacity = 0.14 * swept
    tip.opacity = 0.34 * swept
    blade.opacity = 1 - 0.89 * swept
    edge.opacity = 1 - 0.78 * swept
  }
  return { hub, update }
}

export function aircraft(sample: Snapshot) {
  const body = new THREE.Group()
  const center = sample.center_of_mass_body_m ?? [0, 0, 0]
  body.position.set(-center[0], -center[1], -center[2])
  const isX500 = (sample.collision_template ?? sample.profile) !== 'generic'
  const offsets = sample.rotor_positions_body_m ?? (isX500 ? X500_ROTORS : GENERIC_ROTORS)
  const spins = sample.rotor_spin_directions ?? (isX500 ? ['ccw','ccw','cw','cw'] : ['cw','ccw','cw','ccw'])
  const radius = bladeRadius(offsets, isX500 ? .127 : .105)

  const metal = (color: THREE.ColorRepresentation, metalness = .32) => new THREE.MeshStandardMaterial({ color, metalness, roughness: .42 })
  const carbon = metal(0x242630), trim = metal(0x555867), alloy = metal(0xb2b7c4, .55)
  const shell = metal(0x3f424f, .18), nose = metal(sceneColors.nose, .17)
  const violet = new THREE.MeshBasicMaterial({ color: sceneColors.nose, toneMapped: false })
  const lilac = new THREE.MeshBasicMaterial({ color: 0xcdb3f5, toneMapped: false })

  // All fixed parts share one draw call per finish, independent of the four rotors.
  const parts = new Map<THREE.Material, THREE.BufferGeometry[]>()
  function place(geometry: THREE.BufferGeometry, material: THREE.Material, x: number, y: number, z: number) {
    if (!parts.has(material)) parts.set(material, [])
    const renderGeometry = geometry.index ? geometry.toNonIndexed() : geometry
    if (geometry !== renderGeometry) geometry.dispose()
    parts.get(material)!.push(renderGeometry.translate(x, y, z))
  }
  function tube(start: Vec3, end: Vec3, radius: number, material: THREE.Material) {
    const a = new THREE.Vector3(...start), b = new THREE.Vector3(...end)
    const axis = b.clone().sub(a)
    const geo = new THREE.CylinderGeometry(radius, radius, axis.length(), 16)
    geo.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis.normalize()))
    const midpoint = a.lerp(b, 0.5)
    place(geo, material, midpoint.x, midpoint.y, midpoint.z)
  }
  function cylinder(x: number, y: number, z: number, radius: number, height: number, finish: THREE.Material) {
    place(new THREE.CylinderGeometry(radius, radius, height, 32).rotateX(Math.PI / 2), finish, x, y, z)
  }

  place(plate(.18, .135, .047), carbon, 0, 0, 0)
  place(plate(.184, .138, .007), trim, 0, 0, -.020)
  place(plate(.168, .124, .024), shell, 0, 0, .032)
  place(plate(.108, .083, .008), trim, -.009, 0, .047)
  place(plate(.099, .076, .01), carbon, -.009, 0, .051)
  place(plate(.035, .088, .01), nose, .064, 0, .044)
  for (const side of [-1, 1]) {
    // Bright chevron and matching collars mark forward (+X) regardless of yaw.
    tube([-.009, .021 * side, .057], [.023, 0, .057], .004, lilac)
    place(new THREE.BoxGeometry(.024, .032, .012), violet, .081, .034 * side, .012)
    for (const x of [-.057, .043]) cylinder(x, .05 * side, .044, .0035, .003, trim)
    const y = side * (isX500 ? .132 : .070)
    const z = isX500 ? -.2195 : -.043
    const foot = isX500 ? .125 : .08
    tube([-foot,y,z], [foot,y,z], .008, trim)
    for (const end of [-1, 1]) {
      const x = end * foot
      tube([.057*end,.047*side,-.018], [.61*x,y,z], .009, carbon)
      tube([.61*x,y,z], [.83*x,y,z], .011, alloy)
      tube([.90*x,y,z], [x,y,z], .009, end > 0 ? nose : trim)
    }
  }
  for (let i = 0; i < 4; i++) place(new THREE.BoxGeometry(.003, .044, .001), trim, -.046 + i*.007, 0, .0565)

  const rotors = offsets.map(([x, y, z], i) => {
    const front = x > 0
    const point = (t: number): Vec3 => [x*t, y*t, (z-.041)*t]
    tube(point(.2), point(1), .013, carbon)
    tube(point(.38), point(.53), .016, shell)
    tube(point(.71), point(.79), .014, front ? nose : alloy)
    tube(point(.81), point(.9), .015, trim)
    cylinder(x, y, z-.04, .025, .011, carbon)
    cylinder(x, y, z-.033, .024, .005, front ? violet : lilac)
    cylinder(x, y, z-.021, .022, .02, trim)
    cylinder(x, y, z-.012, .023, .005, alloy)
    cylinder(x, y, z-.005, .017, .01, carbon)
    cylinder(x, y, z+.002, .010, .008, alloy)
    cylinder(x, y, z+.007, .006, .004, carbon)
    const rotor = propeller(radius, spins[i])
    rotor.hub.position.set(x, y, z)
    rotor.hub.rotation.z = i * Math.PI / 3
    body.add(rotor.hub)
    return rotor
  })
  for (const [finish, geometries] of parts) {
    const fixed = new THREE.Mesh(mergeGeometries(geometries), finish)
    geometries.forEach(geometry => geometry.dispose())
    fixed.castShadow = true
    body.add(fixed)
  }

  function update(current: Snapshot, previous: Snapshot | null) {
    const elapsed = previous ? current.sim_time_s - previous.sim_time_s : 0
    rotors.forEach(({ update }, i) => update(current.rotor_speeds_rad_s[i], previous?.rotor_speeds_rad_s[i] ?? 0, elapsed))
  }
  return { body, hubs: rotors.map(r => r.hub), update }
}
