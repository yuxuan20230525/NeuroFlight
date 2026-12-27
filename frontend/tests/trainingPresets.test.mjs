import { test } from 'node:test'
import assert from 'node:assert/strict'
import { getDimensions, networkSizes } from '../src/trainingPresets.ts'

test('PPO preview includes learned std but no unified output bias', () => {
  const spec = { mode: 'flight', dimensions: 32, net_arch: [64, 32] }
  const adapt = { mode: 'trajectory', dimensions: 22, net_arch: [32] }
  assert.equal(getDimensions(spec, null), 32)
  assert.deepEqual(networkSizes(spec, spec, 32), { actor: 4324, critic: 4225 })
  const fields = new FormData()
  fields.set('route-mode', 'position')
  assert.equal(getDimensions(adapt, fields), 19)
  assert.equal(getDimensions(spec, fields), 32)
  assert.deepEqual(networkSizes(adapt, adapt, 19), {actor: 776, critic: 673})
  fields.set('route-mode', 'velocity')
  assert.equal(getDimensions(adapt, fields), 22)
})
