import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readFileSync } from 'node:fs'
import { headingDeclines, gateNames, gateSummary, previewRoute, trajectoryFromForm } from '../src/trajectory.ts'
import { chartSeries } from '../src/trainingMetrics.ts'
import { forkTaskChanges } from '../src/trainingManagement.ts'

const config = JSON.parse(readFileSync(new URL('../../configs/trajectory-ppo.json', import.meta.url)))
const route = config.trajectory

test('创建及派生任务保存航线、步数与用户选择的观测版本', () => {
  const form = new FormData()
  form.set('route-mode', route.variant)
  for (const name of ['peak_m','waypoint_m','rmse_m','settle_steps','velocity_weight']) {
    form.set('route-' + name, String(route[name]))
  }
  route.stages.forEach((stage, i) => {
    for (const [field, key] of Object.entries({shape:'shape', span:'span_m', steps:'segment_steps', repeat:'repeats'})) {
      form.set('route-' + field + '-' + i, String(stage[key]))
    }
  })
  assert.deepEqual(trajectoryFromForm(form, route), route)
  form.set('route-mode','position')
  form.set('route-shape-1','eight')
  form.set('route-repeat-1','3')
  form.delete('route-velocity_weight')
  const parsed = trajectoryFromForm(form, route)
  assert.equal(parsed.variant,'position')
  assert.equal(parsed.stages[1].shape,'eight')
  assert.equal(parsed.stages[1].repeats,3)
  const base = {success:{}, max_episode_steps:500}
  const changes = {trajectory:parsed, max_episode_steps:config.max_episode_steps}
  assert.deepEqual(forkTaskChanges(base,{...base,...changes}),{goal_task_v2:changes})
  assert.equal(route.stages[1].shape,'line')
  form.set('route-peak_m','0.1')
  assert.throws(() => trajectoryFromForm(form, route), /RMSE/)
})

test('途中误差没有样本时留空，途中通过率按阶段重新统计，终点悬停单列', () => {
  const episodes = [
    { step:5, segment:'A', tracking_rmse_m:null, tracking_precision_success:false, hover_success:false },
    { step:9, segment:'A', tracking_rmse_m:.2, tracking_precision_success:true, hover_success:false },
    { step:12, segment:'B', tracking_rmse_m:.1, tracking_precision_success:true, hover_success:true },
  ]
  assert.deepEqual(chartSeries('tracking',episodes).map(p=>p.y),[.2,.1])
  assert.deepEqual(chartSeries('tracking_pass',episodes).map(p=>p.y),[0,50,100])
  assert.deepEqual(chartSeries('terminal',episodes).map(p=>p.y),[0,0,100])
  assert.deepEqual(chartSeries('tracking',[{step:50,segment:'A'}]),[])
})

test('预览调整每段时长保留终点悬停时间，原任务及其他阶段不变', () => {
  const before = structuredClone(route)
  const first = previewRoute(route,1500,1,'circle',700)
  assert.equal(first.max_episode_steps,2200)
  assert.equal(first.trajectory.stages[1].shape,'circle')
  assert.deepEqual(first.trajectory.stages[2],route.stages[2])
  const next = previewRoute(first.trajectory,first.max_episode_steps,1,'eight',350)
  assert.equal(next.max_episode_steps,1500)
  assert.deepEqual(route,before)
  assert.throws(()=>previewRoute(route,1500,1,'line',NaN))
})

test('圆形预览保持原任务放置选择，不改原始航线', () => {
  const centered = {...route,circle_placement:'centered'}
  const next = previewRoute(centered,1500,2,'circle',4800)
  assert.equal(next.trajectory.circle_placement,'centered')
  assert.equal(next.max_episode_steps,5700)
  assert.equal(centered.stages[2].shape,'line')
})

test('速度补偿使用冻结参数，关闭或派生时不会修改父任务', () => {
  const data = JSON.parse(readFileSync(new URL('../../configs/trajectory-guided.json', import.meta.url)))
  const { trajectory: source } = data
  const form = new FormData()
  form.set('route-mode', source.variant)
  for (const field of ['peak_m','waypoint_m','rmse_m','settle_steps','velocity_weight']) form.set('route-' + field, source[field])
  source.stages.forEach((leg,i) => {
    for (const [key,field] of Object.entries({shape:'shape',span:'span_m',steps:'segment_steps',repeat:'repeats'}))
      form.set('route-' + key + '-' + i,leg[field])
  })
  const off=trajectoryFromForm(form,source)
  assert.equal(off.guidance.enabled,false)
  form.set('route-compensate','on')
  form.set('route-forward_s','0.63')
  form.set('route-lateral_s','-0.15')
  form.set('route-max_offset_m','0.7')
  const parsed=trajectoryFromForm(form,source)
  const g={...source.guidance, forward_s:.63,lateral_s:-.15,max_offset_m:.7}
  assert.deepEqual(parsed.guidance,g)
  assert.deepEqual(previewRoute(parsed,data.max_episode_steps,2,'eight',2000).trajectory.guidance,g)
  assert.equal(source.guidance.enabled,true)
  assert.notEqual(source.guidance.lateral_s,g.lateral_s)
  const base={success:{},trajectory:source}
  assert.deepEqual(forkTaskChanges(base,{...base,trajectory:off}).goal_task_v2.trajectory.guidance,off.guidance)
  form.delete('route-lateral_s')
  assert.throws(()=>trajectoryFromForm(form,source))
})

test('直线分项图不把曲线或旧记录的缺失样本记为零', () => {
  const rows=[{step:1,segment:'old'},{step:2,segment:'loop',tracking_along_rmse_m:null},
    {step:3,segment:'line',tracking_along_rmse_m:.02,tracking_lateral_rmse_m:0,tracking_height_rmse_m:.037}]
  for(const [key,value] of Object.entries({along:.02,lateral:0,height:.037}))
    assert.deepEqual(chartSeries(key,rows),[{x:3,y:value,segment:'line'}])
})

test('随机航线提交保留冻结航向、曲率与悬停保护设置', () => {
  const {trajectory} = JSON.parse(readFileSync(new URL('../../configs/trajectory-v2.json', import.meta.url)))
  const form = new FormData()
  for (const field of ['rmse_m','peak_m','waypoint_m','position_scale_m','angular_scale_rad_s','yaw_scale_deg']) {
    form.set('route-'+field,String(trajectory[field] ?? trajectory.motion[field]))
  }
  assert.deepEqual(trajectoryFromForm(form,trajectory),trajectory)
  form.set('route-position_scale_m','0.05')
  assert.equal(trajectoryFromForm(form,trajectory).motion.position_scale_m,0.05)
  assert.equal(trajectory.motion.position_scale_m,0.08)
})

test('三维随机换向预览保留统一时长，固定模板不能替换随机航线', () => {
  const {trajectory: original, max_episode_steps} = JSON.parse(readFileSync(new URL('../../configs/trajectory-weave.json', import.meta.url)))
  const next = previewRoute(original,max_episode_steps,2,'weave-v1',650,.28)
  assert.equal(next.max_episode_steps,max_episode_steps + 50*original.stages[2].repeats)
  assert.ok(next.trajectory.stages.every(l=>l.segment_steps===650 && l.shape==='weave-v1'))
  assert.equal(next.trajectory.stages[2].height_amplitude_m,.28)
  assert.equal(original.stages[2].height_amplitude_m,.35)
  assert.equal(next.trajectory.stages[0].height_amplitude_m,original.stages[0].height_amplitude_m)
  assert.equal(next.trajectory.guidance.enabled,false)
  for (const kind of ['circle','eight','line','random'])
    assert.throws(()=>previewRoute(original,max_episode_steps,2,kind,600))
  assert.throws(()=>previewRoute(original,max_episode_steps,1,'weave-v1',600,-.1))
  const form = new FormData()
  for (const field of ['rmse_m','peak_m','waypoint_m','position_scale_m','angular_scale_rad_s','yaw_scale_deg']) {
    form.set('route-'+field,String(original[field] ?? original.motion[field]))
  }
  original.stages.forEach((leg,i)=>form.set('route-height-'+i,String(leg.height_amplitude_m)))
  form.set('route-height-1','0.22')
  const updated=trajectoryFromForm(form,original)
  assert.equal(updated.stages[1].height_amplitude_m,.22)
  assert.deepEqual(updated.stages[2],original.stages[2])
  assert.equal(original.stages[1].height_amplitude_m,.20)
  const {trajectory: legacy}=JSON.parse(readFileSync(new URL('../../configs/trajectory-v2.json', import.meta.url)))
  assert.throws(()=>previewRoute(legacy,7500,2,'line',600))
  assert.ok(previewRoute(legacy,7500,2,'random',630).trajectory.stages.every(s=>s.segment_steps===630))
})

test('六项验收与奖惩独立冻结，途中位置和航向尺度跟随 RMSE', () => {
  const strict = JSON.parse(readFileSync(new URL('../../configs/trajectory-strict.json', import.meta.url))).trajectory
  const data = new FormData()
  for (const key of gateNames) data.set('route-'+key,String(strict[key]))
  for (const [key,weight] of Object.entries(strict.tracking_rewards)) data.set('tracking-'+key,String(weight))
  strict.stages.forEach((stage,i)=>data.set('route-height-'+i,String(stage.height_amplitude_m)))
  data.set('route-angular_scale_rad_s',String(strict.motion.angular_scale_rad_s))
  assert.deepEqual(trajectoryFromForm(data,strict),strict)
  data.set('route-rmse_m','0.03')
  data.set('route-yaw_rmse_deg','2')
  data.set('tracking-joint','0.025')
  const custom = trajectoryFromForm(data,strict)
  assert.equal(custom.motion.position_scale_m,.03)
  assert.equal(custom.motion.yaw_scale_deg,2)
  assert.equal(custom.tracking_rewards.joint,.025)
  assert.equal(strict.tracking_rewards.joint,.05)
  data.set('route-yaw_peak_deg','1')
  assert.throws(()=>trajectoryFromForm(data,strict), /航向/)
  data.set('route-yaw_peak_deg','10')
  data.delete('tracking-joint')
  assert.throws(()=>trajectoryFromForm(data,strict), /联合加分/)
})

test('六项失败原因、航向度数、航点误差与未完成状态分别显示', () => {
  const gates = Object.fromEntries(gateNames.map(k=>[k,true]))
  assert.equal(gateSummary(null),'移动段未完成')
  assert.equal(gateSummary(gates),'六项全部通过')
  assert.match(gateSummary({...gates,waypoint_m:false,yaw_peak_deg:false}),/定时航点、航向峰值/)
  const episodes = [{step:20,segment:'A',tracking_yaw_peak_rad:Math.PI/18,tracking_waypoint_peak_m:.137}]
  assert.equal(chartSeries('motionYawPeak',episodes)[0].y,10)
  assert.equal(chartSeries('waypointPeak',episodes)[0].y,.137)
})

test('v4 保存位置和航向均方系数，保持旧任务完整', () => {
  const v4 = JSON.parse(readFileSync(new URL('../../configs/trajectory-aligned.json', import.meta.url))).trajectory
  const form = new FormData()
  for (const k of gateNames) form.set('route-'+k, String(v4[k]))
  v4.stages.forEach((v,i)=>form.set('route-height-'+i,String(v.height_amplitude_m)))
  form.set('route-angular_scale_rad_s',String(v4.motion.angular_scale_rad_s))
  for (const [k,v] of Object.entries(v4.tracking_rewards)) form.set('tracking-'+k,String(v))
  assert.deepEqual(trajectoryFromForm(form,v4),v4)
  form.set('tracking-yaw_mse','0.035')
  assert.equal(trajectoryFromForm(form,v4).tracking_rewards.yaw_mse,.035)
  assert.equal(v4.tracking_rewards.yaw_mse,.06)
  form.delete('tracking-position_mse')
  assert.throws(()=>trajectoryFromForm(form,v4),/位置均方/)
})

test('同种子各航向分开统计，其他模式改善不掩盖切向退步', () => {
  assert.deepEqual(headingDeclines({fixed:0, independent:1, tangent:-9}), ['沿路径转向少通过 9 条'])
  assert.deepEqual(headingDeclines({fixed:1}), [])
  assert.deepEqual(headingDeclines(), [])
})
