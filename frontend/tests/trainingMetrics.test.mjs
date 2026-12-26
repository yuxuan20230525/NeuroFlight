import assert from 'node:assert/strict'
import { test } from 'node:test'
import { chartSeries, episodeChartWindow, episodeHistory, movingEpisodes, rateWindow, recentTrackingRates, withEarlierEpisodes } from '../src/trainingMetrics.ts'

test('长任务的近期训练曲线使用实际范围，无需为已从窗口移出的记录留白', () => {
  const progress = [
    { type: 'progress', step: 1_026_304, attempt_id: 1, episodes: [{ step: 1_026_064, return: 499 }] },
    { type: 'progress', step: 1_179_648, attempt_id: 2, episodes: [{ step: 1_179_338, return: 25 }] },
  ]
  const series = chartSeries('returns', episodeHistory(progress))
  assert.deepEqual(episodeChartWindow(series, progress, 0), { domain: [1_026_064, 1_179_338], recent: true })
  assert.deepEqual(series.map(({ y, segment }) => [y, segment]), [[499, '1'], [25, '2']])
})

test('完整窗口对齐实验实际起步，空曲线不增加近期范围标签', () => {
  for (const start of [0, 128_000_000]) {
    const progress = [
      { type: 'progress', step: start, attempt_id: 1 },
      { type: 'progress', step: start + 512, attempt_id: 1, episodes: [{ step: start + 500, return: 499 }] },
    ]
    assert.deepEqual(episodeChartWindow(chartSeries('returns', episodeHistory(progress)), progress, start),
      { domain: [start, start + 500], recent: false })
  }
  assert.equal(episodeChartWindow([], [], 0), undefined)
})

test('训练曲线保留同一次更新中的每个真实回合步号', () => {
  const episodes = episodeHistory([{ type: 'progress', step: 512, attempt_id: 1, episode_return: 8, episodes: [
    { step: 261, length: 240, return: 4, position_rmse_m: 0.4, steady_state_error_m: 0.5 },
    { step: 501, length: 240, return: 8, position_rmse_m: 0.2, arrival_time_s: 0, steady_state_error_m: 0.2 },
  ] }])
  assert.deepEqual(chartSeries('returns', episodes), [{ x: 261, y: 4, segment: '1' }, { x: 501, y: 8, segment: '1' }])
  assert.deepEqual(chartSeries('length', episodes).map((point) => point.y), [240, 240])
  assert.deepEqual(chartSeries('position', episodes).map((point) => point.y), [0.4, 0.2])
  assert.deepEqual(chartSeries('arrival', episodes), [{ x: 501, y: 0, segment: '1' }])
  assert.deepEqual(chartSeries('steady', episodes).map((point) => point.y), [0.5, 0.2])
})

test('训练任务和位置精度成功率单独统计，恢复段独立', () => {
  const episodes = episodeHistory([
    { type: 'progress', step: 512, attempt_id: 1, episodes: [
      { step: 250, task_success: true, position_precision_success: false },
      { step: 500, task_success: false, position_precision_success: true },
    ] },
    { type: 'progress', step: 768, attempt_id: 2, episodes: [{ step: 750, task_success: true, position_precision_success: false }] },
  ])
  assert.deepEqual(chartSeries('success', episodes).map((point) => point.y), [100, 50, 100])
  assert.deepEqual(chartSeries('precision', episodes).map((point) => point.y), [0, 50, 0])
  assert.equal(chartSeries('success', episodes).at(-1).segment, '2')
})

test('历史聚合与资源曲线继续可读取', () => {
  const episodes = episodeHistory([{ type: 'progress', step: 256, attempt_id: 1, episode_return: 13, position_rmse_m: 2 }])
  assert.deepEqual(chartSeries('returns', episodes), [{ x: 256, y: 13, segment: '1' }])
  assert.deepEqual(chartSeries('length', episodes), [])
  const resources = [{ attempt_id: 1, measured_at: 500, rss_bytes: 8 * 2 ** 20, cpu_percent: 120 }]
  assert.deepEqual(chartSeries('rss', episodes, resources), [{ x: 0, y: 8, segment: '1' }])
  assert.deepEqual(chartSeries('cpu', episodes, resources), [{ x: 0, y: 120, segment: '1' }])
})

test('评分曲线保留失败回合的零分，并按真实回合结尾显示确认时刻与末尾时长', () => {
  const episodes = episodeHistory([{ type: 'progress', step: 1600, attempt_id: 1, episodes: [
    { step: 500, return: 450 },
    { step: 550, return: 20, stable_confirmation_s: null, tail_stable_s: 0, early_arrival_bonus: 0, sustained_hover_bonus: 0 },
    { step: 1050, return: 463, stable_confirmation_s: 3, first_stable_start_s: 2, tail_stable_s: 8,
      early_arrival_bonus: 4, sustained_hover_bonus: 8 },
    { step: 1550, return: 438, stable_confirmation_s: 10, first_stable_start_s: 9, tail_stable_s: 1,
      early_arrival_bonus: 0.5, sustained_hover_bonus: 1 },
  ] }])
  assert.deepEqual(chartSeries('stable_arrival', episodes).map(({ x, y }) => [x, y]), [[1050, 3], [1550, 10]])
  assert.deepEqual(chartSeries('tail_hover', episodes).map((point) => point.y), [0, 8, 1])
  assert.deepEqual(chartSeries('early_bonus', episodes).map((point) => point.y), [0, 4, 0.5])
  assert.deepEqual(chartSeries('hover_bonus', episodes).map((point) => point.y), [0, 8, 1])
})

test('五项末段连续达标曲线与精度、任务成功分开计算', () => {
  const charts = ['position_hold','linear_hold','tilt_hold','yaw_success','angular']
  const keys = ['position_success','linear_speed_success','tilt_success','yaw_success','angular_speed_success']
  const episodes = keys.map((_,i) => ({ segment: '1', step: i+1, task_success: false, yaw_precision_success: true,
    ...Object.fromEntries(keys.map((k,j) => [k,i===j])) }))
  charts.forEach((chart,i) => {
    const values = chartSeries(chart, episodes)
    assert.equal(values.findIndex(p => p.y > 0), i)
    assert.equal(values.at(-1).y, 20)
  })
  assert.equal(chartSeries('success', episodes).at(-1).y, 0)
  assert.equal(chartSeries('yaw_precision', episodes).at(-1).y, 100)
})

const allGates = { rmse_m: true, p95_m: true, peak_m: true, waypoint_m: true, yaw_rmse_deg: true, yaw_peak_deg: true }

test('途中位置四项和航向两项分别按回合联合判定，独立于末段和途中六项联合通过率', () => {
  const episodes = Object.keys(allGates).map((name, i) => ({
    segment: '1', step: i + 1, tracking_gate_results: { ...allGates, [name]: false },
    tracking_precision_success: false, position_precision_success: true, yaw_precision_success: true,
  }))
  const rates = recentTrackingRates(episodes, 1, true)
  assert.deepEqual(rates, { position: 200 / 6, yaw: 400 / 6 })
  assert.equal(chartSeries('tracking_position', episodes).at(-1).y, rates.position)
  assert.equal(chartSeries('tracking_yaw', episodes).at(-1).y, rates.yaw)
  assert.equal(chartSeries('tracking_pass', episodes).at(-1).y, 0)
  for (const key of ['precision', 'yaw_precision']) assert.equal(chartSeries(key, episodes).at(-1).y, 100)
})

test('途中精度只取本训练段最近 20 个已结束回合，移动段未完成两项均失败', () => {
  const episodes = episodeHistory([
    { type: 'progress', attempt_id: 1, episodes: [{ step: 1, tracking_gate_results: null }] },
    { type: 'progress', attempt_id: 2, episodes: [
      { step: 2, tracking_gate_results: null },
      ...Array.from({ length: rateWindow - 1 }, (_, i) => ({ step: i + 3, tracking_gate_results: allGates })),
      { step: 22, tracking_gate_results: null },
    ] },
    { type: 'progress', attempt_id: 2, step: 23, episodes: [] },
  ])
  assert.deepEqual(recentTrackingRates(episodes, 2, true), { position: 95, yaw: 95 })
  assert.deepEqual(recentTrackingRates(episodes, 3, true), { position: undefined, yaw: undefined })
  assert.deepEqual(chartSeries('tracking_yaw', episodes).slice(0, 3).map(p => p.y), [0, 0, 50])
})

test('旧航线只使用原位置判定，缺失的途中航向不借用末段或六项结果', () => {
  const old = [{ segment: '1', step: 1, tracking_precision_success: true, yaw_precision_success: true }]
  assert.deepEqual(recentTrackingRates(old, 1, false), { position: 100, yaw: undefined })
  assert.deepEqual(recentTrackingRates(old, 1, true), { position: undefined, yaw: undefined })
  assert.deepEqual(chartSeries('tracking_yaw', old), [])
})

test('长回合补齐历史时排除其他训练段、未完成、更新及重复的回合', () => {
  const visible = [{ segment: '2', step: 400, tracking_gate_results: allGates }]
  const samples = [600,500,400,300,200,100].map(step => ({
    attempt_id: step === 100 ? 1 : 2, completed: step !== 300, metrics: { step, tracking_gate_results: null },
  }))
  const merged = withEarlierEpisodes(visible, samples, 2, 450)
  assert.deepEqual(merged.map(e => e.step), [200, 400])
  assert.deepEqual(recentTrackingRates(merged, 2, true), { position: 50, yaw: 50 })
  assert.deepEqual(withEarlierEpisodes([], samples, 2, 450).map(e => e.step), [200, 400])
})

test('途中分母只含转移、跟踪和穿越，提前失败仍在分母中', () => {
  assert.equal(movingEpisodes({episodes: 100}), 100)
  const groups = {hover: {episodes: 15}, yaw: {episodes: 10}, transfer: {episodes: 10},
    track: {episodes: 25}, race: {episodes: 40}}
  assert.equal(movingEpisodes({episodes: 100, task_groups: groups, tracking_windows: 70}), 75)
  assert.equal(movingEpisodes({episodes: 15, task_groups: {hover: groups.hover}}), 0)
})

test('静止任务挤出旧回合后，当前窗口不沿用过期的途中通过率', () => {
  const rows = [{segment: '1', step: 1, tracking_gate_results: allGates},
    {segment: '1', step: 2, tracking_gate_results: null},
    ...Array.from({length: rateWindow - 1}, (_, i) => ({segment:'1', step: i+3}))]
  assert.deepEqual(recentTrackingRates(rows, 1, true), {position:0, yaw:0})
  assert.deepEqual(recentTrackingRates([...rows,{segment:'1',step:22}], 1, true),
    {position:undefined, yaw:undefined})
})
