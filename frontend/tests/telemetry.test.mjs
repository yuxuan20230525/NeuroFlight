import assert from 'node:assert/strict'
import { test } from 'node:test'
import { attitudeDegrees, decodeSnapshot, isNewSnapshot, STALE_AFTER_MS, streamStatus } from '../src/telemetry.ts'

const sample = {
  schema_version: 1,
  session_id: 'test-session',
  sequence: 17,
  tick: 220,
  sim_time_s: 0.88,
  profile: 'x500',
  position_world: [0.2, -0.3, 1.1],
  orientation_xyzw: [0, 0, 0, 1],
  linear_velocity_world: [0, 0.1, 0],
  angular_velocity_body: [-0.2, 0, 0],
  rotor_speeds_rad_s: [755, 768, 760, 761],
  ground_contact: false,
}

test('验证完整快照并保留真实位置和姿态', () => {
  assert.deepEqual(decodeSnapshot(JSON.stringify(sample)), sample)
})

test('校验当前会话的机型几何、转速上限和旋转方向', () => {
  const configured = {
    ...sample,
    rotor_max_speeds_rad_s: [810, 810, 850, 850],
    rotor_positions_body_m: [[0.1, 0.14, 0.05], [-0.1, 0.14, 0.05], [-0.1, -0.14, 0.05], [0.1, -0.14, 0.05]],
    collision_template: 'generic',
    center_of_mass_body_m: [0, 0, 0],
    rotor_spin_directions: ['cw', 'ccw', 'cw', 'ccw'],
  }
  assert.deepEqual(decodeSnapshot(JSON.stringify(configured)), configured)
  for (const override of [
    { rotor_max_speeds_rad_s: [810, 0, 850, 850] },
    { rotor_positions_body_m: [[0.1, 0.14]] },
    { rotor_spin_directions: ['cw', 'cw', 'unknown', 'ccw'] },
    { collision_template: 'unrecognized' },
    { center_of_mass_body_m: [0, 0] },
  ]) assert.equal(decodeSnapshot(JSON.stringify({ ...configured, ...override })), null)
})

test('拒绝损坏事件、无效值和非单位姿态', () => {
  for (const raw of [null, '{}', '{bad', JSON.stringify({ ...sample, schema_version: 2 }),
    JSON.stringify({ ...sample, tick: -1 }), JSON.stringify({ ...sample, position_world: [1, 2] }),
    JSON.stringify({ ...sample, orientation_xyzw: [0, 0, 0, 0] }),
    JSON.stringify({ ...sample, linear_velocity_world: [NaN, 0, 0] }),
    JSON.stringify({ ...sample, rotor_speeds_rad_s: [10, 10, -1, 10] })]) {
    assert.equal(decodeSnapshot(raw), null)
  }
})

test('同一会话只前进，新会话允许时钟与步数重新开始', () => {
  assert.equal(isNewSnapshot(null, sample), true)
  assert.equal(isNewSnapshot(sample, sample), false)
  assert.equal(isNewSnapshot(sample, { ...sample, sequence: 19, tick: 219 }), false)
  assert.equal(isNewSnapshot(sample, { ...sample, sequence: 19, sim_time_s: 0.77 }), false)
  assert.equal(isNewSnapshot(sample, { ...sample, sequence: 20, tick: 241, sim_time_s: 0.964 }), true)
  assert.equal(isNewSnapshot(sample, { ...sample, session_id: 'new-session', sequence: 0, tick: 0, sim_time_s: 0 }), true)
})

test('断线或超时标注旧快照，连接建立前不伪造状态', () => {
  assert.equal(streamStatus(false, false, 0), 'offline')
  assert.equal(streamStatus(true, false, 0), 'connecting')
  assert.equal(streamStatus(true, true, STALE_AFTER_MS - 1), 'live')
  assert.equal(streamStatus(true, true, STALE_AFTER_MS), 'stale')
  assert.equal(streamStatus(false, true, 1), 'stale')
})

test('使用 XYZW 四元数计算机体横滚、俯仰和偏航', () => {
  const half = Math.sin(Math.PI / 4)
  const rounded = (angles) => angles.map((angle) => Math.round(angle) || 0)
  assert.deepEqual(rounded(attitudeDegrees([half, 0, 0, half])), [90, 0, 0])
  assert.deepEqual(rounded(attitudeDegrees([0, half, 0, half])), [0, 90, 0])
  assert.deepEqual(rounded(attitudeDegrees([0, 0, half, half])), [0, 0, 90])
})

test('模型回合切换可重置决策步数，缺失或无效的策略指标不能渲染', () => {
  const policy = { episode: 1, seed: 13, decision_step: 500, target_position_m: [1, 0, 1.2],
    target_yaw_rad: 1, position_error_m: 0.1, yaw_error_rad: -0.03, hold_s: 0, task_success: false, end_reason: 'time_limit' }
  const last = { ...sample, policy }
  const next = { ...sample, sequence: sample.sequence + 1,
    policy: { ...policy, episode: 2, seed: 16, decision_step: 0, end_reason: null, task_success: null } }
  assert.deepEqual(decodeSnapshot(JSON.stringify(last)), last)
  assert.deepEqual(decodeSnapshot(JSON.stringify(next)), next)
  assert.ok(isNewSnapshot(last, next))
  for (const invalid of [{ target_position_m: [0, 1] }, { position_error_m: -1 },
    { yaw_error_rad: undefined }, { hold_s: -2 }, { task_success: 'true' }, { decision_step: 0.5 }]) {
    assert.equal(decodeSnapshot(JSON.stringify({ ...sample, policy: { ...policy, ...invalid } })), null)
  }
})

test('轨迹快照校验阶段、参考速度、途经点和路线坐标', () => {
  const policy = { episode: 1, seed: 3, decision_step: 12, target_position_m: [1, 0, 1],
    target_yaw_rad: 0, position_error_m: .12, yaw_error_rad: 0, hold_s: 0, task_success: null, end_reason: null }
  const tracking = { phase:'track', velocity_m_s:[0,1,0], rmse_m:.04, passed:1, total:2, guide_m:[[0,0,1],[1,1,1]] }
  const decode = change => decodeSnapshot(JSON.stringify({...sample, policy:{...policy, tracking:{...tracking, ...change}}}))
  assert.deepEqual(decode({}).policy.tracking,tracking)
  const guided={guidance_position_m:[1,.3,1],guidance_limited:false}
  assert.deepEqual(decode(guided).policy.tracking,{...tracking,...guided})
  for(const bad of [{guidance_limited:true},{guidance_position_m:[1,2,3]},{...guided,guidance_limited:1},
    {...guided,guidance_position_m:[1,2,NaN]}]) assert.equal(decode(bad),null)
  assert.equal(decode({phase:'settle',rmse_m:null}).policy.tracking.rmse_m,null)
  for (const bad of [{phase:['track']}, {phase:'preview'}, {velocity_m_s:[0,1]}, {passed:3}, {rmse_m:-1},
    {guide_m:[[1,0,1]]}, {guide_m:[[0,0,1],[1,2,NaN]]}]) assert.equal(decode(bad),null)
})

test('空间门使用仿真的世界坐标、单位法向和实际通过半径', () => {
  const gate = { center_m: [1, 2, 1.5], normal: [0, 1, 0] }
  const tracking = { phase: 'track', velocity_m_s: [0, 1, 0], rmse_m: .04, passed: 1, total: 2,
    guide_m: [[0, 0, 1], [1, 2, 1.5]], horizon: 500, speed_cap_m_s: 2, yaw_mode: 'fixed',
    crossed_gates: 1, space_gates: 1 }
  const policy = { episode: 1, seed: 3, decision_step: 12, target_position_m: [1, 2, 1.5],
    target_yaw_rad: 0, position_error_m: .12, yaw_error_rad: 0, hold_s: 0, task_success: null, end_reason: null }
  const decode = change => decodeSnapshot(JSON.stringify({ ...sample, policy: { ...policy,
    tracking: { ...tracking, ...change } } }))
  const geometry = { gate_planes: [gate], gate_radius_m: .24 }
  assert.deepEqual(decode(geometry).policy.tracking, { ...tracking, ...geometry })
  assert.deepEqual(decode({}).policy.tracking, tracking)
  for (const invalid of [
    { ...geometry, gate_radius_m: 0 },
    { ...geometry, gate_planes: [] },
    { ...geometry, gate_planes: [{ ...gate, normal: [0, 3, 0] }] },
    { ...geometry, gate_planes: [null] },
  ]) assert.equal(decode(invalid), null)
})

test('空间门渲染与通过判定使用同一个世界平面', async () => {
  const { spaceGates } = await import('../src/FlightField.ts')
  const { sceneColors } = await import('../src/sceneColors.ts')
  const { Vector3 } = await import('three')
  const plane = { center_m: [1, 2, 1.5], normal: [0, 1, 0] }
  const overlay = spaceGates({ gate_planes: [plane], gate_radius_m: .24, crossed_gates: 0 })
  const [ring] = overlay.group.children
  assert.deepEqual(ring.position.toArray(), plane.center_m)
  const normal = new Vector3(0, 0, 1).applyQuaternion(ring.quaternion)
  assert.ok(normal.distanceTo(new Vector3(...plane.normal)) < 1e-12)
  assert.equal(ring.geometry.parameters.outerRadius, .24)
  assert.equal(ring.material.color.getHexString(), sceneColors.reference.slice(1).toLowerCase())
  overlay.markPassed(1)
  assert.equal(ring.material.color.getHexString(), sceneColors.gateCleared.slice(1).toLowerCase())
})

test('统一 Actor 静态悬停与原地转向允许零途经点和零空间门', () => {
  const tracking = {phase:'hold',velocity_m_s:[0,0,0],rmse_m:null,passed:0,total:0,
    guide_m:[[0,0,1],[0,0,1]],horizon:500,speed_cap_m_s:1,yaw_mode:'fixed',
    crossed_gates:0,space_gates:0,gate_planes:[],gate_radius_m:.2}
  const policy = {episode:1,seed:0,decision_step:0,target_position_m:[0,0,1],target_yaw_rad:0,
    position_error_m:.1,yaw_error_rad:0,hold_s:0,task_success:null,end_reason:null}
  const decode = change => decodeSnapshot(JSON.stringify({...sample,policy:{...policy,tracking:{...tracking,...change}}}))
  assert.deepEqual(decode({}).policy.tracking,tracking)
  assert.ok(decode({phase:'settle'}))
  for(const bad of [{phase:'track'},{horizon:undefined},{space_gates:1},{passed:1}]) assert.equal(decode(bad),null)
})
