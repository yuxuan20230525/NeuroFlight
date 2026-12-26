import assert from 'node:assert/strict'
import test from 'node:test'
import { chartSeries, episodeHistory } from '../src/trainingMetrics.ts'
import { checkpointId, forkTaskChanges, initialFilters, parseForkOverrides, runsQuery } from '../src/trainingManagement.ts'
import { parsePositionErrorExample, rewardSummaryFrom, stableTimeLabel } from '../src/trainingScoring.ts'
import { goalTaskV2FromForm, isGoalTaskV2, isUnifiedGoalTask, successV2FromForm } from '../src/trainingTaskV2.ts'

const position = { stages: [] }
const defaultCourse = { initial_stage: 'A', max_stage: 'C', window_episodes: 100, success_threshold: 0.9 }
const success = { position_m: 0.01, linear_speed_m_s: 0.01, tilt_deg: 0.5, yaw_error_deg: 0.5, angular_speed_rad_s: 0.001, hold_s: 1 }

function formV2() {
  const form = new FormData()
  form.set('max_episode_steps', '720')
  for (const [key, value] of Object.entries(success)) form.set(`success-${key}`, String(value))
  form.set('yaw_weight', '0.02')
  form.set('unified-window_episodes', '150')
  form.set('unified-success_threshold', '0.92')
  for (const [stage, value] of [0.02, 0.06, 0.35].entries()) {
    for (const key of ['max_speed_m_s', 'max_horizontal_m_s', 'max_vertical_m_s']) {
      form.set(`speed-${stage}-${key}`, String(value))
    }
  }
  return form
}

test('v2 工作站只提交统一课程，保留位置范围与精确门槛', () => {
  const form = formV2()
  const task = goalTaskV2FromForm(form, position, defaultCourse)
  assert.equal(task.max_episode_steps, 720)
  assert.equal(task.position_task, position)
  assert.deepEqual(task.success, success)
  assert.deepEqual(task.curriculum, { ...defaultCourse, window_episodes: 150, success_threshold: 0.92 })
  assert.equal(task.yaw_curriculum, undefined)
  assert.deepEqual(Object.keys(task.speed_curriculum), ['stages'])
  assert.deepEqual(task.speed_curriculum.stages.map((stage) => stage.max_speed_m_s), [0.02, 0.06, 0.35])
  assert.equal(isGoalTaskV2(task), true)
  assert.equal(isUnifiedGoalTask(task), true)
  assert.equal(isGoalTaskV2(position), false)
  assert.equal(isUnifiedGoalTask({ ...task, curriculum: {} }), false)
  form.set('success-angular_speed_rad_s', '')
  assert.equal(Number.isNaN(successV2FromForm(form).success.angular_speed_rad_s), true)
})

test('Fork 仅提交真的配置变更并使用确定检查点编号', () => {
  const task = goalTaskV2FromForm(formV2(), position, defaultCourse)
  assert.deepEqual(forkTaskChanges(task, { ...task, success: { ...task.success } }), {})
  const changes = forkTaskChanges(task, { ...task, max_episode_steps: 500, success: { ...task.success, yaw_error_deg: 0.3 } })
  assert.equal(changes.goal_task_v2.max_episode_steps, 500)
  assert.equal(changes.goal_task_v2.success.yaw_error_deg, 0.3)
  assert.equal(changes.goal_task_v2.speed_curriculum, undefined)
  assert.deepEqual(forkTaskChanges(task, { ...task, curriculum: { ...task.curriculum, success_threshold: 0.99 } }), {
    goal_task_v2: { curriculum: { success_threshold: 0.99 } },
  })
  assert.deepEqual(forkTaskChanges(task, { ...task, curriculum: { ...task.curriculum, initial_stage: 'B' } }), {
    goal_task_v2: { curriculum: { initial_stage: 'B' } },
  })
  assert.deepEqual(forkTaskChanges(null, task), { goal_task_v2: task })
  assert.equal(checkpointId('checkpoints/00000001-000000001024'), '00000001-000000001024')
  assert.deepEqual(parseForkOverrides('{"net_arch":[32,32]}'), { net_arch: [32, 32] })
  assert.throws(() => parseForkOverrides('['), /JSON/)
  assert.throws(() => parseForkOverrides('[]'), /对象/)
})

test('历史 v2 可读取，并可在 Fork 中设置统一课程门槛', () => {
  const { curriculum, ...task } = goalTaskV2FromForm(formV2(), position, defaultCourse)
  const legacy = {
    ...task, yaw_curriculum: { stage_b_step: 512, stage_c_step: 1024 },
    speed_curriculum: { ...task.speed_curriculum, stage_b_step: 256, stage_c_step: 512 },
  }
  assert.equal(isGoalTaskV2(legacy), true)
  assert.equal(isUnifiedGoalTask(legacy), false)
  assert.deepEqual(forkTaskChanges(legacy, { ...legacy, curriculum: defaultCourse }, defaultCourse), {})
  assert.deepEqual(forkTaskChanges(legacy, { ...legacy, curriculum }, defaultCourse), {
    goal_task_v2: { curriculum: { window_episodes: 150, success_threshold: 0.92 } },
  })
})

test('列表查询区分回收站和正常状态并编码中文搜索', () => {
  assert.equal(runsQuery(initialFilters), '/api/training/runs')
  assert.equal(runsQuery({ ...initialFilters, scope: 'paused' }), '/api/training/runs?status=paused')
  const url = new URL(runsQuery({
    ...initialFilters, scope: 'trash', search: ' 悬停 ', algo: 'sac', category: '3', group: '5', sort: 'step',
  }), 'http://localhost')
  assert.deepEqual(Object.fromEntries(url.searchParams), {
    trash: 'true', q: '悬停', algo: 'sac', category_id: '3', group_id: '5', sort: 'step',
  })
})

test('航向达标与航向精度分别按恢复段计算，并跳过旧回合的缺失值', () => {
  const data = episodeHistory([
    { type: 'progress', step: 500, attempt_id: 1, episodes: [{ step: 500 }] },
    { type: 'progress', step: 1000, attempt_id: 1, episodes: [{ step: 1000, yaw_precision_success: true, yaw_success: false }] },
    { type: 'progress', step: 1500, attempt_id: 1, episodes: [{ step: 1500, yaw_precision_success: false, yaw_success: true }] },
    { type: 'progress', step: 500, attempt_id: 2, episodes: [{ step: 500, yaw_precision_success: false, yaw_success: true }] },
  ])
  assert.deepEqual(chartSeries('yaw_precision', data), [
    { x: 1000, y: 100, segment: '1' },
    { x: 1500, y: 50, segment: '1' },
    { x: 500, y: 0, segment: '2' },
  ])
  assert.deepEqual(chartSeries('yaw_success', data), [
    { x: 1000, y: 0, segment: '1' },
    { x: 1500, y: 50, segment: '1' },
    { x: 500, y: 100, segment: '2' },
  ])
})

test('新建和派生只提交表单实际设置的评分权重，零分保持有效', () => {
  const form = formV2()
  const legacy = goalTaskV2FromForm(form, position, defaultCourse)
  assert.equal(Object.hasOwn(legacy, 'scoring'), false)
  const defaults = { position_weight: 1, early_arrival_max: 5, sustained_hover_max: 10 }
  for (const [key, value] of Object.entries(defaults)) form.set(`scoring-${key}`, String(value))
  const standard = goalTaskV2FromForm(form, position, defaultCourse)
  assert.deepEqual(standard.scoring, defaults)
  assert.deepEqual(forkTaskChanges(legacy, standard, defaultCourse, defaults), {})
  form.set('scoring-position_weight', '1.7')
  form.set('scoring-early_arrival_max', '0')
  form.set('yaw_weight', '0.45')
  form.set('example_position_error_m', '0.2')
  const custom = goalTaskV2FromForm(form, position, defaultCourse)
  assert.equal(custom.yaw_weight, 0.45)
  assert.equal(Object.hasOwn(custom, 'example_position_error_m'), false)
  assert.deepEqual(forkTaskChanges(standard, custom), {
    goal_task_v2: { yaw_weight: 0.45, scoring: { position_weight: 1.7, early_arrival_max: 0, sustained_hover_max: 10 } },
  })
})

test('评分展示使用服务返回的上界，区分未达到、无记录和零秒', () => {
  const sum = {
    version: 'position-yaw-stable-reward-v3', max_episode_steps: 500,
    control_dt_s: 0.02, control_hz: 50, nominal_duration_s: 10,
    weights: { position_weight: 1, early_arrival_max: 5, sustained_hover_max: 10 },
    formulas: { base_step: 'exp(−Σ加权代价)' },
    limits: {
      base_step_max: 1, base_episode_max: 500, early_arrival_max: 5, sustained_hover_max: 10,
      yaw_penalty_max_per_step: 0.04, episode_return_upper_bound: 515, attainability: '可证明的上界',
    },
  }
  assert.equal(rewardSummaryFrom(sum), sum)
  const example = { position_error_m: 0.2, position_cost: 0.036, base_step_reward: 0.96464, loss_from_full_score: 0.03536 }
  const preview = { ...sum, position_error_example: example }
  assert.equal(rewardSummaryFrom(preview), preview)
  assert.equal(rewardSummaryFrom({ ...preview, position_error_example: { ...example, position_cost: '0.036' } }), null)
  assert.equal(rewardSummaryFrom({ ...sum, limits: { ...sum.limits, episode_return_upper_bound: '515' } }), null)
  assert.equal(rewardSummaryFrom(undefined), null)
  assert.equal(stableTimeLabel(null), '未达到')
  assert.equal(stableTimeLabel(undefined), '无记录')
  assert.equal(stableTimeLabel(0), '0 s')
})

test('示例位置误差接受非负十进制输入，保留零并拒绝无效格式', () => {
  for (const [input, expected] of [['0.20', 0.2], [' .35 ', 0.35], ['0', 0], ['2e-4', 0.0002]]) {
    assert.equal(parsePositionErrorExample(input), expected)
  }
  for (const input of ['', ' ', '-0.20', '0x2', '0.2 m', 'NaN', '1e999']) {
    assert.equal(parsePositionErrorExample(input), null)
  }
})

test('精度 PPO 创建配置与连续门槛统计独立于末段平均精度', () => {
  const form = formV2()
  for (const k of ['early_arrival_max','sustained_hover_max','position_weight']) form.set('scoring-'+k, '1')
  const profile = { version: 'precision-ppo-v1', yaw_levels_deg: { A: [30], B: [45,60,90], C: [120,150,180] } }
  assert.deepEqual(goalTaskV2FromForm(form, position, defaultCourse, profile).precision, profile)
  const episodes = episodeHistory([{ type: 'progress', step: 512, attempt_id: 1, episodes: [
    { step: 500, position_success: false, angular_speed_success: true, position_precision_success: true },
  ] }])
  assert.equal(chartSeries('position_hold',episodes)[0].y,0)
  assert.equal(chartSeries('angular',episodes)[0].y,100)
  assert.equal(chartSeries('precision',episodes)[0].y,100)
})

test('精度代价可编辑，派生只提交改动并保留来源参数', () => {
  const form = formV2()
  for (const k of ['early_arrival_max', 'sustained_hover_max', 'position_weight']) form.set('scoring-'+k,'1')
  const precision = { cost_caps: { position: .18, yaw: .08 }, half_cost_multiples: { position: 3, yaw: 4 } }
  const original = goalTaskV2FromForm(form, position, defaultCourse, precision)
  form.set('cost_caps-yaw','0')
  form.set('half_cost_multiples-position','1.7')
  form.set('bonus_mode','segments')
  const edited = goalTaskV2FromForm(form, position, defaultCourse, precision)
  assert.deepEqual(edited.precision, { cost_caps: { position: .18, yaw: 0 },
    half_cost_multiples: { position: 1.7, yaw: 4 }, bonus_mode: 'segments' })
  assert.equal(original.precision.cost_caps.yaw, .08)
  assert.deepEqual(forkTaskChanges(original, edited), { goal_task_v2: { precision: {
    cost_caps: { yaw: 0 }, half_cost_multiples: { position: 1.7 }, bonus_mode: 'segments' } } })
})

test('五项平均扣分读取最近 100 个已结束回合的实际贡献，忽略更早回合', async () => {
  const { recentRewards, precisionKeys } = await import('../src/trainingScoring.ts')
  const row = { return: 450, early_arrival_bonus: 1, sustained_hover_bonus: 2,
    reward_components: Object.fromEntries(precisionKeys.map(k => ['precision_'+k,-4])) }
  const result = recentRewards([{return:0}, ...Array(100).fill(row)])
  assert.deepEqual([result.count, result.reward, result.total, result.early, result.hover], [100,450,-20,1,2])
  assert.equal(recentRewards([]),null)
  assert.equal(recentRewards([{ return: 1 }]),null)
})
