import test from 'node:test'
import assert from 'node:assert/strict'
import { bladeRadius, rotorPhaseDelta, sweptFraction } from '../src/rotorVisuals.ts'

test('rotor phase follows actual speeds, simulated elapsed time and spin direction', () => {
  assert.equal(rotorPhaseDelta(0, 100, .02, 'cw'), -1)
  assert.equal(rotorPhaseDelta(0, 100, .02, 'ccw'), 1)
  assert.equal(rotorPhaseDelta(50, 90, 0, 'ccw'), 0)
  assert.equal(rotorPhaseDelta(50, 90, -1, 'ccw'), 0)
  assert.equal(rotorPhaseDelta(0, 0, 1, 'cw'), -0)
})

test('rotor disk fades in with speed, preserving stationary blades', () => {
  assert.equal(sweptFraction(0), 0)
  assert.ok(sweptFraction(200) > sweptFraction(100))
  assert.equal(sweptFraction(1000), 1)
})

test('propellers respect actual spacing on custom airframes', () => {
  const hubs = [[.174, .174, .06], [.174, -.174, .06], [-.174, .174, .06], [-.174, -.174, .06]]
  assert.equal(bladeRadius(hubs, .127), .127)
  hubs[3][1] = .08
  assert.ok(2 * bladeRadius(hubs, .127) < .174 - .08)
})

test('airframe rendering preserves the configured center, hub positions and simulated spin', async () => {
  const { aircraft } = await import('../src/Aircraft.ts')
  const sample = {
    profile: 'custom',
    collision_template: 'generic',
    center_of_mass_body_m: [.01, -.02, .003],
    rotor_positions_body_m: [[.19, .13, .065], [.15, -.14, .06], [-.14, -.125, .07], [-.15, .14, .06]],
    rotor_spin_directions: ['ccw', 'cw', 'cw', 'ccw'],
    rotor_speeds_rad_s: [20, 20, 40, 40],
    sim_time_s: 1,
  }
  const model = aircraft(sample)
  model.hubs.forEach((hub, i) => {
    assert.deepEqual(hub.position.toArray(), sample.rotor_positions_body_m[i])
    assert.deepEqual(hub.getWorldPosition(hub.position.clone()).toArray(),
      sample.rotor_positions_body_m[i].map((x, j) => x - sample.center_of_mass_body_m[j]))
  })
  const start = model.hubs.map(hub => hub.rotation.z)
  model.update(sample, null)
  model.update(sample, sample)
  assert.deepEqual(model.hubs.map(hub => hub.rotation.z), start)
  model.update({ ...sample, sim_time_s: 1.05 }, sample)
  const movement = model.hubs.map((hub, i) => Math.round(hub.rotation.z - start[i]))
  assert.deepEqual(movement, [1, -1, -2, 2])
})
