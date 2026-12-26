import { yawNames, type YawMode } from './trajectory.ts'
import type { CurriculumProgress, EpisodeSample, UnifiedCurriculum, CourseStage } from './trainingTaskV2.ts'
import { useEffect, useState } from 'react'
import type { RevisionRef } from './configuration.ts'
import { post, errorText } from './api.ts'
import { flightFromForm, flightOverview, flightTitle, flightWeights, type FlightSettings, missionNames,
  referenceFlightTitle, referenceInputs, unifiedFlightTitle, type ReferenceObservation, type FlightPreview, type Mission } from './flightTask.ts'
import { courseStages, successFields, successKeys } from './trainingTaskV2.ts'
import { scoreValue } from './trainingScoring.ts'

export function UnifiedFlight({defaults, vehicle, scene, wizard, reference}: {
  wizard?: boolean; defaults: FlightPreview; vehicle: RevisionRef | null; scene: RevisionRef | null
  reference?: ReferenceObservation
}) {
  const { unified: u, curriculum: c, scoring, success } = defaults.draft
  const [fields, setFields] = useState<FormData | null>(null)
  const [preview, setPreview] = useState<FlightPreview | null>(null)
  const [error, setError] = useState('')
  const selection = JSON.stringify({vehicle, scene})

  useEffect(() => {
    const abort = new AbortController()
    setPreview(null)
    setError('')
    const timer = setTimeout(async () => {
      try {
        const example = fields?.get('flight-example') ?? defaults.example_error_m
        if (example === '') throw new Error('请填写示例误差。')
        const body = { ...JSON.parse(selection), example_error_m: Number(example),
          goal_task_v2: fields ? flightFromForm(fields, defaults.draft) : defaults.draft }
        const p = await post<FlightPreview>('/api/training/unified/preview', body, abort.signal)
        if (!abort.signal.aborted) setPreview(p)
      } catch (err) {
        if (!abort.signal.aborted) setError(errorText(err))
      }
    }, 200)
    return () => { clearTimeout(timer); abort.abort() }
  }, [fields, selection, defaults])

  const number = (name: string, label: string, value: number, step: string | number = 'any') =>
    <label key={name}>{label}<input name={'flight.' + name} type="number" min={0} step={step} defaultValue={value} required /></label>
  return <div className="flight-editor" onInput={event => {
    const form = event.currentTarget.closest('form')
    if (form) setFields(new FormData(form))
  }}>
    <fieldset data-wizard-step={wizard ? 2 : undefined} className="task-basics">
      <legend>{reference ? referenceFlightTitle : flightTitle}</legend>
      {reference ? <p>在悬停观测上增加{referenceInputs}。前视时间 {reference.lookahead_s.toFixed(2)} s，关闭补偿。</p> :
        <p>手动新建从零初始化。全程使用同一个网络，关闭补偿。方案 B 的蒸馏单独执行。</p>}
      {preview?.timing && <p>航线按机型余量调速，弯道提前减速。悬停配平时航向角加速度上限 {scoreValue(preview.timing.yaw_acceleration_rad_s2, 'rad/s²')}，航向角加加速度上限 {scoreValue(preview.timing.yaw_jerk_rad_s3, 'rad/s³')}。</p>}
      <p>阶段 {c.initial_stage} → {c.max_stage}。每档最近 {c.window_episodes} 个已结束回合成功率须严格高于 {c.success_threshold * 100}%，同时通过各任务和轨迹航向检查。</p>
      <div className="form-columns">
        {number('unified.task_min_samples','各任务最少回合',u.task_min_samples,1)}
        {number('unified.task_success_floor','各任务成功率下限（0–1）',u.task_success_floor)}
        {number('unified.mode_min_fraction','各航向最低占比（0–1）',u.mode_min_fraction)}
        {number('unified.mode_success_floor','各航向成功率下限（0–1）',u.mode_success_floor)}
      </div>
      {courseStages.map(stage => <details key={stage} className="training-advanced" open={stage === c.initial_stage}>
        <summary>阶段 {stage} · 任务比例与速度档</summary>
        <div className="form-columns">
          {(Object.keys(missionNames) as Mission[]).map(key => number('unified.mix_percent.' + stage + '.' + key,
            missionNames[key] + '（%）',u.mix_percent[stage][key],1))}
          {number('unified.yaw_practice_deg.'+stage,'转向专项范围（°）',u.yaw_practice_deg[stage])}
          {u.speeds_m_s[stage].map((v,i) => number('unified.speeds_m_s.' + stage + '.' + i, '速度档 ' + (i+1) + '（m/s）', v))}
        </div>
      </details>)}
    </fieldset>
    <div data-wizard-step={wizard ? 3 : undefined}>
    <details className="training-advanced">
      <summary>航线、回合和末段稳定条件</summary>
      <div className="form-columns">
        {number('max_episode_steps','回合安全上限（步）',defaults.draft.max_episode_steps,1)}
        {number('unified.endpoint_s','终点停留（s）',u.endpoint_s)}
        {number('unified.pause_probability','途中停车概率（0–1）',u.pause_probability)}
        {number('unified.pause_s','停车时间（s）',u.pause_s)}
        {number('unified.race_multiplier','穿越速度倍率',u.race_multiplier)}
        {number('unified.gate_radius_m','空间门半径（m）',u.gate_radius_m)}
        {successKeys.map(k => number('success.'+k,successFields[k].label+'（'+successFields[k].unit+'）',success[k]))}
      </div>
    </details>
    <fieldset className="reward-scoring">
      <legend>奖励与评分</legend>
      <div className="form-columns">
        {Object.entries(u.weights).map(([k,v]) => number('unified.weights.'+k,flightWeights[k] ?? k,v))}
        {number('scoring.early_arrival_max','早到分上限',scoring.early_arrival_max)}
        {number('scoring.sustained_hover_max','持续悬停分上限',scoring.sustained_hover_max)}
        <label>示例位置误差（m）<input name="flight-example" type="number" min={0} step="any" required defaultValue={defaults.example_error_m}/></label>
      </div>
      <div className="flight-example" aria-live="polite">
        {error ? <p className="form-feedback error">{error}</p> : !preview ? <p>正在校验配置…</p> : <>
          <p>移动段单步示例 · 各方向单独偏离 {preview.example_error_m} m，其余误差和加分为零</p>
          {Object.entries(preview.example).map(([key,row]) => <p key={key}>{flightWeights[key]}扣 {row.deduction.toFixed(6)} 分 · 实得 {row.score.toFixed(6)} 分</p>)}
          <p>{preview.summary.control_hz} Hz · 最长回合理论上界 {scoreValue(preview.summary.limits.episode_return_upper_bound,'分')}</p>
          <p>{preview.summary.limits.attainability}</p>
          <details><summary>计分规则</summary>{Object.values(preview.summary.formulas).map(line => <p key={line}>{line}</p>)}</details>
        </>}
      </div>
    </fieldset>
    </div>
  </div>
}

function percentage(rate: number | null | undefined) {
  return rate == null ? '—' : (rate * 100).toFixed(1) + '%'
}

export function FlightProgress({ settings, course, stage, progress, sample, dimensions }: {
  settings: FlightSettings; course: UnifiedCurriculum; stage: CourseStage
  progress: CurriculumProgress | null; sample?: EpisodeSample | null; dimensions?: number
}) {
  const { stats, rows, level, gears, speed, raceSpeed } = flightOverview(settings, stage, sample, progress)
  const modes = Object.keys(yawNames) as YawMode[]
  const count = stats?.sample_count
  const full = count === course.window_episodes
  const failures = full ? [
    ...rows.filter(row => row.share && row.group?.passed === false).map(row => missionNames[row.key]),
    ...modes.filter(mode => stats?.heading_modes?.[mode]?.passed === false).map(mode => yawNames[mode]),
  ] : []
  const rate = count && stats ? stats.success_count / count : null
  return <section className="flight-progress" aria-label="混合课程进度">
    <header>
      <h3>{unifiedFlightTitle(dimensions)}</h3>
      <strong>{stage} 阶段 · 第 {level != null ? level + 1 : '—'} / {gears} 档</strong>
    </header>
    <div className="flight-limits">
      {sample?.task_kind && <span>本回合 <b>{missionNames[sample.task_kind]}</b>
        {sample.episode_horizon != null && ' · ' + sample.episode_horizon.toLocaleString('zh-CN') + ' 步'}</span>}
      <span>跟踪限速 <b>{scoreValue(speed, 'm/s')}</b></span>
      {raceSpeed != null && <span>穿越限速 <b>{scoreValue(raceSpeed, 'm/s')}</b></span>}
    </div>
    <div className="flight-window">
      <span>同档训练 · 带探索 · {count ?? '—'} / {course.window_episodes} 回合</span>
      <span>联合成功 <b>{percentage(rate)}</b>{stats && '（' + stats.success_count + '/' + count + '）'}</span>
    </div>
    <table aria-label="同档各任务成功率">
      <thead><tr><th>训练任务</th><th>配置占比</th><th>成功 / 样本</th><th>成功率</th><th>分项判定</th></tr></thead>
      <tbody>{rows.map(({key, group, share, status}) => (
        <tr key={key} className={!share ? 'inactive' : undefined}>
          <th scope="row">{missionNames[key]}</th><td>{share}%</td>
          <td>{group ? group.successes + ' / ' + group.episodes : '—'}</td>
          <td><div className="flight-rate">
            {group?.success_rate != null && <span aria-hidden="true"><i style={{width: percentage(group.success_rate)}} /></span>}
            {percentage(group?.success_rate)}</div></td>
          <td className={group?.episodes ? group.passed ? 'met' : 'pending' : undefined}>{status}</td>
        </tr>
      ))}</tbody>
    </table>
    <div className="flight-headings">
      <span>跟踪与穿越合计</span>
      {modes.map(mode => {
        const group = stats?.heading_modes?.[mode]
        return <span key={mode}>{yawNames[mode]} <b>{group?.episodes ? group.successes + '/' + group.episodes : '—'}</b></span>
      })}
    </div>
    <p>满窗后联合成功率须 &gt; {scoreValue(course.success_threshold * 100,'%')}，各任务至少 {settings.task_min_samples} 回合且成功率 ≥ {scoreValue(settings.task_success_floor * 100,'%')}。
      {full && rate != null && rate <= course.success_threshold && <span className="pending"> 联合成功率未达标。</span>}
      {!!failures.length && <span className="pending"> {failures.join('、')}未达标。</span>}</p>
    <details>
      <summary>分航向数据与判定规则</summary>
      <p>课程窗口随检查点恢复，换档后重新累计。配置占比用于采样，成功率以各类实际结束的回合为分母。</p>
      <p>仅统计三维跟踪与高速穿越，共 {stats?.trajectory_count ?? '—'} 回合。每种航向占比 ≥ {scoreValue(settings.mode_min_fraction * 100,'%')}，成功率 ≥ {scoreValue(settings.mode_success_floor * 100,'%')}。以下按任务拆分，仅供诊断。</p>
      {Object.entries(stats?.headings_by_task ?? {}).map(([name, groups]) =>
        <div className="flight-headings" key={name}>
          <span>{missionNames[name as Mission]}</span>
          {modes.map(mode => {
            const g = groups[mode]
            return <span key={mode}>{yawNames[mode]} <b>{g?.episodes ? g.successes + '/' + g.episodes : '—'}</b></span>
          })}
        </div>)}
    </details>
  </section>
}
