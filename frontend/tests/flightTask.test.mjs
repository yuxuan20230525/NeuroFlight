import assert from 'node:assert/strict'
import test from 'node:test'
import { flightFromForm, flightTitle, referenceFlightTitle, referenceTrainingOptions,
  referenceTransferFacts, unifiedFlightTitle } from '../src/flightTask.ts'
import { recentTrackingRates } from '../src/trainingMetrics.ts'

test('flight draft updates only existing numeric leaves, without mutating the server defaults', () => {
  const draft = { unified: {version: 'flight', weights: { yaw: .2 }, mix_percent: { A: {hover: 18} },
    speeds_m_s: { A: [.5,.6] }}, success: {hold_s: 1} }
  const form = new FormData()
  form.set('flight.unified.version', 'old')
  form.set('flight.unified.weights.yaw', '0.14')
  form.set('flight.unified.speeds_m_s.A.1', '.7')
  form.set('flight.unified.mix_percent.A.hover','20')
  form.set('flight-example','5')
  form.set('flight.unified.hold_anchor', '1')
  const result = flightFromForm(form, draft)
  assert.deepEqual(result, { unified: { version:'flight', weights:{yaw:.14}, mix_percent:{A:{hover:20}},
    speeds_m_s:{A:[.5,.7]} }, success:{hold_s:1} })
  assert.equal(draft.unified.weights.yaw, .2)
  form.set('flight.unified.weights.yaw', '')
  assert.throws(() => flightFromForm(form, draft))
})

test('hover does not dilute tracking ratios but early failures still count', () => {
  const passed = {rmse_m:true,p95_m:true,peak_m:true,waypoint_m:true,yaw_rmse_deg:true,yaw_peak_deg:true}
  const episodes = [passed,undefined,undefined,null].map((tracking_gate_results,i) =>
    ({segment:'1',step:i+1,tracking_gate_results}))
  assert.deepEqual(recentTrackingRates(episodes,1,true), {position:50, yaw:50})
})

test('formal B shows the loaded pilot and the independent offline teacher, C has no teacher', async () => {
  const {transferFacts} = await import('../src/flightTask.ts')
  const src = {version:'unified-transfer-v1', phase:'formal', arm:'B', source_run:'old',
    checkpoint_id:'teacher-step', pilot_run:'new', pilot_checkpoint_id:'student-step', actor_sha256:'hash'}
  const facts = Object.fromEntries(transferFacts(src))
  assert.equal(facts['实际载入的短训检查点'], 'new / student-step')
  assert.equal(facts['离线教师'], 'old / teacher-step')
  assert.equal(transferFacts({...src,phase:'pilot',arm:'C'}).length,2)
  assert.deepEqual(transferFacts({}), [])
})

test('30D creation sends the observation version and displays the frozen source separately', () => {
  const source = {
    source_run: 'hover-run', checkpoint_id: 'checkpoint', step: 42_393_600, source_model_sha256: 'source-hash',
  }
  const defaults = { version: 'planned-reference-v1', dimensions: 30, lookahead_s: 0.3, steps: 256_000_000, source }
  assert.deepEqual(referenceTrainingOptions(defaults), { reference_observation_version: 'planned-reference-v1' })
  const facts = Object.fromEntries(referenceTransferFacts({ ...source, source_step: source.step }))
  assert.equal(facts['原始策略来源'], 'hover-run / checkpoint')
  assert.equal(facts['来源检查点步数'], '42,393,600 步')
  assert.equal(facts['来源模型 SHA-256'], 'source-hash')
  assert.deepEqual(referenceTransferFacts({}), [])
  assert.equal(unifiedFlightTitle(30), referenceFlightTitle)
  assert.match(unifiedFlightTitle(32), /32 维航向预判/)
  assert.equal(unifiedFlightTitle(23), flightTitle)
  assert.equal(unifiedFlightTitle(undefined), flightTitle)
})

test('flight monitor separates stage sampling weights, signed-off results and current gear limits', async () => {
  const {flightOverview} = await import('../src/flightTask.ts')
  const settings = {
    mix_percent: {C:{hover:15,yaw:10,transfer:10,track:25,race:40}},
    speeds_m_s: {C:[.8,1.1]}, race_multiplier:1.5, task_min_samples:5,
  }
  const progress = {stage:'C', speed_level:0, task_groups:{
    hover:{successes:17,episodes:17,success_rate:1,passed:true},
    race:{successes:1,episodes:39,success_rate:1/39,passed:false},
    track:{successes:3,episodes:3,success_rate:1,passed:false},
  }}
  const summary = flightOverview(settings,'C',null,progress)
  assert.equal(summary.speed,.8)
  assert.ok(Math.abs(summary.raceSpeed-1.2)<1e-9)
  assert.equal(summary.rows[4].share,40)
  assert.equal(summary.rows[4].group.episodes,39)
  assert.deepEqual(summary.rows.map(r=>r.status),['达标','暂无样本','暂无样本','样本不足','未达标'])
  const next = flightOverview(settings,'C',{speed_level:1},progress)
  assert.equal(next.speed,1.1)
  assert.equal(next.stats,null)
  assert.equal(next.rows[4].group,undefined)
})

test('a disabled race has no limit or failure, and statistics never cross stages', async () => {
  const {flightOverview} = await import('../src/flightTask.ts')
  const settings={mix_percent:{A:{hover:25,yaw:20,transfer:25,track:30,race:0}},
    speeds_m_s:{A:[.5]},race_multiplier:1.5,task_min_samples:5}
  const result=flightOverview(settings,'A',{speed_level:0},{stage:'B',speed_level:0})
  assert.equal(result.rows.at(-1).status,'未启用')
  assert.equal(result.raceSpeed,undefined)
  assert.equal(result.stats,null)
  assert.equal(flightOverview(settings,'A',null,null).speed,undefined)
})
