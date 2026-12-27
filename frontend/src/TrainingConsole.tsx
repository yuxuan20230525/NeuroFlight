import { t, tr } from './i18n.ts'
import { gateLabels, gateNames, gateSummary, headingDeclines, yawNames, type GateName, type HeadingDeltas, type HeadingStats } from './trajectory.ts'
import { useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import { errorText, post, useApi } from './api.ts'
import { TrainingForm } from './TrainingWizard.tsx'
import { ModelExport } from './ModelExport.tsx'
import type { GoalTask } from './GoalTaskFields.tsx'
import { FlightProgress } from './UnifiedFlight.tsx'
import { missionNames, unifiedFlightTitle, type Mission } from './flightTask.ts'
import { TrainingCharts } from './TrainingCharts.tsx'
import { CourseTimeline } from './CourseTimeline.tsx'
import './trainingWorkspace.css'
import { courseStages, yawDegreesPerStage } from './trainingTaskV2.ts'
import type { CurriculumProgress, EpisodeSample, GoalTaskV2 } from './trainingTaskV2.ts'
import { precisionKeys, precisionTerms, recentRewards, rewardSummaryFrom, scoreValue } from './trainingScoring.ts'
import { ConfirmRunAction, GroupingManagement, RunFilterFields, RunProperties } from './RunOrganization.tsx'
import { EpisodeFacts, EpisodeHistory, FrozenConfiguration, useFrozenConfiguration } from './RunSnapshot.tsx'
import { ForkExperiment } from './ForkExperiment.tsx'
import { initialFilters, runRoot, runsQuery } from './trainingManagement.ts'
import type { ForkOrigin, ForkRequest, Grouping, RunFilters, RunMetadata } from './trainingManagement.ts'
import { episodeHistory, movingEpisodes, rateWindow, recentTrackingRates, withEarlierEpisodes } from './trainingMetrics.ts'
import type { TrainingProgress } from './trainingMetrics.ts'

type Algorithm = 'ppo' | 'sac'
type TrainingStatus = 'starting' | 'running' | 'pausing' | 'stopping' | 'paused' | 'stopped' | 'completed' | 'interrupted' | 'failed'
type TrainingAction = 'pause' | 'stop' | 'resume'
type RecoveryAction = 'trash' | 'purge' | 'restore'
type TargetPosition = [number, number, number]
type ContinuationCandidate = { path: string; step: number }
type CheckpointSource = {
  source_run_id: string
  source_checkpoint: string | null
  source_step: number | null
  estimated_checkpoint: string
  estimated_step: number
}
type Continuation = CheckpointSource & {
  additional_steps: number
}
type Retarget = CheckpointSource & {
  source_target_position_m: TargetPosition
  target_position_m: TargetPosition | null
}
type RetargetRequest = { steps: number; target_position_m: TargetPosition }

const statusLabel: Record<TrainingStatus, string> = {
  starting: '正在启动', running: '训练中', pausing: '正在暂停', stopping: '正在停止', paused: '已暂停',
  stopped: '已停止', completed: '已完成', interrupted: '已中断', failed: '失败',
}

type RunSummary = RunMetadata & {
  task_version?: string | null
  net_arch?: number[]
  custom_hook?: { name: string; sha256: string } | null
  id: string
  algo: Algorithm | null
  status: TrainingStatus
  step: number
  target_steps: number | null
  seed: number
  cpu_threads: number
  buffer_size: number | null
  created_at: string
  updated_at: string
  cpu_percent: number | null
  rss_bytes: number | null
  peak_rss_bytes: number | null
  artifact_bytes: number | null
  error: string | null
  warning: string | null
  attempt_id: string | number | null
  contract?: { observation_dimensions?: number; observation_contract_version?: string }
  goal_task?: GoalTask | null
  goal_task_v2?: GoalTaskV2 | null
  fork?: ForkOrigin | null
  actor_initialization?: 'fresh' | 'legacy_ppo_actor' | null
}

type GearStats = {
  episodes: number; successes: number; moving: number; tracking_passes: number; completed: number
  hover_passes: number; tracking_rmse_m: number | null; tracking_lateral_rmse_m: number | null
  tracking_along_rmse_m?: number | null; tracking_height_rmse_m?: number | null
  tracking_p95_m?: number | null; tracking_peak_m?: number | null; yaw_rmse_deg?: number | null
  missed_space_gates?: number | null
}
type GearReview = {
  stage: string; level: number; step: number; speed_m_s: number; race_speed_m_s: number | null
  zero: GearStats; current: GearStats; tasks: Partial<Record<Mission, GearStats>>
  headings?: Partial<Record<keyof HeadingStats, GearStats>>
  previous?: { step: number; total: GearStats; race: GearStats | null }
  new_failures: number; recovered: number
}
type RunDetail = RunSummary & {
  gear_review?: GearReview | null
  target_position_m: TargetPosition | null
  current_episode?: EpisodeSample | null
  curriculum_progress?: CurriculumProgress | null
  precision_review?: { step: number; stages: Record<string, {
    yaw_limit_deg: number; episodes: number; completed: number; successes: number; mean_steady_m_full: number | null
    mean_yaw_deg_full?: number | null; mean_hold_s?: number | null
    heading_modes?: HeadingStats
    mean_return?: number
    tracking_gate_passes?: Record<GateName, number>
    task_groups?: CurriculumProgress['task_groups']
    tracking_windows?: number
    tracking_passes?: number
    hover_passes?: number
    comparison?: {heading_deltas?: HeadingDeltas; previous_step: number; success_delta: number; return_delta: number; return_up_success_down: boolean}
    gates: Record<'position' | 'linear_speed' | 'tilt' | 'yaw' | 'angular_speed', number>
  }> }
  max_episode_steps?: number
  control_hz?: number
  ppo_n_steps?: number | null
  batch_size?: number
  continuation_candidate: ContinuationCandidate | null
  continuation: Continuation | null
  retarget: Retarget | null
  metrics: TrainingProgress[]
  checkpoints: { step: number; path: string; attempt_id: string | number; bytes?: number; valid?: boolean; error?: string | null }[]
  resources?: { attempt_id: string | number; measured_at: number; cpu_percent: number | null; rss_bytes: number | null; peak_rss_bytes: number | null }[]
  attempts?: {
    attempt_id: string | number; status: TrainingStatus; started_at: number; finished_at: number | null;
    start_step: number; end_step: number | null; restored_from: string | null
  }[]
}

const maxSteps = 4294967295
const targetAxes = ['X', 'Y', 'Z'] as const
const continuationHeading = 'continue-training'
function count(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toLocaleString('zh-CN')
}

function memory(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : `${(value / 2 ** 20).toFixed(1)} MiB`
}

function targetFromForm(form: FormData): TargetPosition {
  return targetAxes.map((axis) => {
    const value = form.get(`target-${axis}`)
    return value === null || value === '' ? NaN : Number(value)
  }) as TargetPosition
}

function TargetFields({ position, legend }: { position: TargetPosition; legend: string }) {
  return <fieldset>
    <legend>{tr(legend)}</legend>
    <div className="vector-fields">{targetAxes.map((axis, index) => <label key={axis}>{axis}
      <input name={`target-${axis}`} type="number" min={axis === 'Z' ? 0 : -3} max={3} step="any" defaultValue={position[index]} required />
    </label>)}</div>
  </fieldset>
}

function Position({ value, decimals }: { value: TargetPosition; decimals?: number }) {
  const coordinates = decimals === undefined ? value : value.map((coordinate) => coordinate.toFixed(decimals))
  return <code>({coordinates.join(', ')}) m</code>
}

function TargetRanges({ values }: { values: GoalTask['stages'][number]['target_range_m'] }) {
  return <code>{values.map(([low, high], index) => `${targetAxes[index]} [${low}, ${high}]`).join(' · ')} m</code>
}

function ContinueTraining({ candidate, increment, active, create }: {
  candidate: ContinuationCandidate; increment: number; active: string | null; create: (steps: number) => Promise<void>
}) {
  const [steps, setSteps] = useState<number | null>(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const limit = maxSteps - candidate.step
  const valid = steps !== null && Number.isInteger(steps) && steps >= increment && steps <= limit && steps % increment === 0

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!valid || pending || active !== null) return
    setPending(true)
    setError(null)
    try { await create(steps) } catch (failure) { setError(errorText(failure)) } finally { setPending(false) }
  }

  return <section className="continuation-panel" aria-labelledby={continuationHeading}>
    <h3 id={continuationHeading} tabIndex={-1}>{t("从检查点续训")}</h3>
    <dl className="run-facts">
      <div><dt>{t("候选检查点")}</dt><dd>{count(candidate.step)} {t("步")}<code>{candidate.path}</code></dd></div>
    </dl>
    {limit < increment ? <p className="section-empty">{t("累计步数已达到可续训上限。")}</p> :
      <form className="typed-form continuation-form" onSubmit={(event) => void submit(event)}>
        <div className="continuation-inputs">
          <label>{t("新增训练步数")}<input name="additional_steps" type="number" min={increment} max={limit} step={increment} required
            value={steps ?? ''} onChange={(event) => setSteps(event.target.value === '' ? null : event.target.valueAsNumber)} /></label>
          <div className="continuation-estimate">
            <span>{t("预计累计步数")}</span><output aria-live="polite">{tr(valid ? `${count(candidate.step + steps)} 步` : '—')}</output>
          </div>
        </div>
        <p className="continuation-note">{t("续训创建独立实验，继承原权重、优化器、课程与累计步数。累计步数以实际加载的检查点为准。")}</p>
        {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
        <button className="action-button primary" type="submit" disabled={pending || !valid || active !== null}>{tr(pending ? '正在创建…' : '创建续训实验')}</button>
        {active !== null && <p className="form-feedback neutral">{t("已有训练任务正在占用运行槽。")}</p>}
      </form>}
  </section>
}

function RetargetTraining({ candidate, sourceTarget, increment, active, create }: {
  candidate: ContinuationCandidate; sourceTarget: TargetPosition; increment: number; active: string | null;
  create: (fields: RetargetRequest) => Promise<void>
}) {
  const [target, setTarget] = useState(sourceTarget)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const sameTarget = sourceTarget.every((value, index) => value === target[index])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (sameTarget || pending || active !== null) return
    const form = new FormData(event.currentTarget)
    setPending(true)
    setError(null)
    try {
      await create({ steps: Number(form.get('steps')), target_position_m: targetFromForm(form) })
    } catch (failure) {
      setError(errorText(failure))
    } finally {
      setPending(false)
    }
  }

  function focusContinuation() {
    const heading = document.getElementById(continuationHeading)
    heading?.scrollIntoView({ block: 'center' })
    heading?.focus({ preventScroll: true })
  }

  return <section className="continuation-panel retarget-panel" aria-labelledby="retarget-training">
    <h3 id="retarget-training">{t("用此模型训练新目标")}</h3>
    <dl className="run-facts">
      <div><dt>{t("来源悬停目标")}</dt><dd><Position value={sourceTarget} /></dd></div>
      <div><dt>{t("候选检查点")}</dt><dd>{count(candidate.step)} {t("步")}<code>{candidate.path}</code></dd></div>
    </dl>
    <form className="typed-form continuation-form" onChange={(event) => {
      setTarget(targetFromForm(new FormData(event.currentTarget)))
      setError(null)
    }} onSubmit={(event) => void submit(event)}>
      <div className="retarget-coordinates"><TargetFields position={sourceTarget} legend="新悬停目标（米）" /></div>
      <label className="retarget-steps">{t("本次训练步数")}<input name="steps" type="number" min={increment} max={maxSteps} step={increment} required /></label>
      <p className="continuation-note">{t("新实验从 0 步开始，只加载来源模型权重。")}</p>
      {sameTarget && <p className="continuation-note" role="status">{t("目标位置相同，可以")}<button className="run-link continuation-jump" type="button" onClick={focusContinuation}>{t("从检查点续训")}</button>。</p>}
      {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
      <button className="action-button primary" type="submit" disabled={pending || sameTarget || !target.every(Number.isFinite) || active !== null}>{tr(pending ? '正在创建…' : '创建新目标实验')}</button>
      {active !== null && <p className="form-feedback neutral">{t("已有训练任务正在占用运行槽。")}</p>}
    </form>
  </section>
}

function ContinuationLineage({ continuation, status, select }: {
  continuation: Continuation; status: TrainingStatus; select: (id: string) => void
}) {
  const actual = continuation.source_step !== null && continuation.source_checkpoint !== null
  const fallback = actual && (continuation.source_step !== continuation.estimated_step ||
    continuation.source_checkpoint !== continuation.estimated_checkpoint)
  const earlier = continuation.source_step !== null && continuation.source_step < continuation.estimated_step

  return <section className="continuation-panel" aria-labelledby="continuation-source">
    <h3 id="continuation-source">{t("续训来源")}</h3>
    <dl className="run-facts">
      <div><dt>{t("来源实验")}</dt><dd><button className="run-link" type="button" onClick={() => select(continuation.source_run_id)}>{continuation.source_run_id}</button></dd></div>
      <div><dt>{t("新增步数")}</dt><dd>{count(continuation.additional_steps)} {t("步")}</dd></div>
      {(!actual || fallback) && <div><dt>{t("候选检查点")}</dt><dd>{count(continuation.estimated_step)} {t("步")}<code>{continuation.estimated_checkpoint}</code></dd></div>}
      {actual && <div><dt>{t("实际加载")}</dt><dd>{count(continuation.source_step)} {t("步")}<code>{continuation.source_checkpoint}</code></dd></div>}
    </dl>
    {!actual && <p className="continuation-note">{tr(status === 'starting' || status === 'running' ? '正在校验来源检查点。' : '尚未确认来源检查点。')}</p>}
    {fallback && <p className="continuation-note">{tr(earlier ? '已回退到较早的有效检查点。' : '已加载另一处有效检查点。')}{t("累计步数按实际加载的步数计算。")}</p>}
  </section>
}

function RetargetLineage({ retarget, status, select, migration }: {
  retarget: Retarget; status: TrainingStatus; select: (id: string) => void; migration: boolean
}) {
  const actual = retarget.source_step !== null && retarget.source_checkpoint !== null
  const changed = actual && (retarget.source_step !== retarget.estimated_step ||
    retarget.source_checkpoint !== retarget.estimated_checkpoint)
  const earlier = retarget.source_step !== null && retarget.source_step < retarget.estimated_step

  return <section className="continuation-panel" aria-labelledby="retarget-source">
    <h3 id="retarget-source">{tr(migration ? '迁移 Actor 来源' : '新目标模型来源')}</h3>
    <dl className="run-facts">
      <div><dt>{t("来源实验")}</dt><dd><button className="run-link" type="button" onClick={() => select(retarget.source_run_id)}>{retarget.source_run_id}</button></dd></div>
      <div><dt>{t("原悬停目标")}</dt><dd><Position value={retarget.source_target_position_m} /></dd></div>
      {retarget.target_position_m && <div><dt>{t("新悬停目标")}</dt><dd><Position value={retarget.target_position_m} /></dd></div>}
      {(!actual || changed) && <div><dt>{t("候选检查点")}</dt><dd>{count(retarget.estimated_step)} {t("步")}<code>{retarget.estimated_checkpoint}</code></dd></div>}
      {actual && <div><dt>{t("实际加载")}</dt><dd>{count(retarget.source_step)} {t("步")}<code>{retarget.source_checkpoint}</code></dd></div>}
    </dl>
    {!actual && <p className="continuation-note">{tr(status === 'starting' || status === 'running' ? '正在校验来源检查点。' : '尚未确认来源检查点。')}</p>}
    {changed && <p className="continuation-note">{tr(earlier ? '已回退到较早的有效检查点。' : '已加载另一处有效检查点。')}</p>}
  </section>
}

function readable(value: number | null | undefined) {
  return value != null && Number.isFinite(value) ? String(Number(value.toPrecision(5))) : '—'
}

function HeadingResults({ groups }: { groups: HeadingStats }) {
  return <>{(Object.keys(yawNames) as (keyof HeadingStats)[]).map(mode => {
    const g = groups[mode]
    return g && <div key={mode}><dt>{tr(yawNames[mode])}</dt>
      <dd>{tr(g.episodes ? g.successes+'/'+g.episodes : '暂无样本')}</dd></div>
  })}</>
}

function GearComparison({ data }: { data: GearReview }) {
  const { current, zero, tasks } = data
  const cm = (value: number | null | undefined) => value == null ? '—' : readable(value * 100) + ' cm'
  return <section className="run-subsection">
    <h3>{t("同档诊断 ·")} {data.stage} {t("阶段第")} {data.level + 1} {t("档 · 关闭探索")}</h3>
    <p className="continuation-note">{t("第 0 步与")} {count(data.step)} {t("步使用相同航线和初态。 速度上限")} {readable(data.speed_m_s)} m/s{tr(data.race_speed_m_s != null && '，高速穿越 ' + readable(data.race_speed_m_s) + ' m/s')}{t("。 此项仅用于诊断，不参与最高档选优。")}</p>
    <dl className="run-facts">
      <div><dt>{t("联合通过 · 第 0 步 → 当前复核")}</dt><dd>{zero.successes}/{zero.episodes} → {current.successes}/{current.episodes}</dd></div>
      {data.previous && <div><dt>{t("上次同档复核 ·")} {count(data.previous.step)} {t("步")}</dt>
        <dd>{data.previous.total.successes}/{data.previous.total.episodes}
          {tr(data.previous.race && ' · 高速 RMSE ' + cm(data.previous.race.tracking_rmse_m))}</dd></div>}
      <div><dt>{t("转为成功 / 新增失败")}</dt><dd>{data.recovered} / {data.new_failures}</dd></div>
      <div><dt>{t("跑满")}</dt><dd>{current.completed}/{current.episodes}</dd></div>
      <div><dt>{t("途中六项通过")}</dt><dd>{tr(current.moving ? current.tracking_passes+'/'+current.moving : '无移动样本')}</dd></div>
      <div><dt>{t("末段稳定（全部任务）")}</dt><dd>{current.hover_passes}/{current.episodes}</dd></div>
      {Object.entries(tasks).map(([name,g]) => <div key={name}>
        <dt>{tr(missionNames[name as Mission])} {t("· 联合通过")}</dt><dd>{g.successes}/{g.episodes}</dd>
      </div>)}
      {tasks.race && <>
        <div><dt>{t("高速穿越 · 末段稳定")}</dt><dd>{tasks.race.hover_passes}/{tasks.race.episodes}</dd></div>
        <div><dt>{t("高速穿越 · 途中六项通过")}</dt><dd>{tasks.race.tracking_passes}/{tasks.race.episodes}</dd></div>
        <div><dt>{t("高速穿越 · 位置 RMSE 均值")}</dt><dd>{cm(tasks.race.tracking_rmse_m)}</dd></div>
        <div><dt>{t("高速穿越 · 横向 RMSE 均值")}</dt><dd>{cm(tasks.race.tracking_lateral_rmse_m)}</dd></div>
        <div><dt>{t("高速穿越 · 沿程 RMSE 均值")}</dt><dd>{cm(tasks.race.tracking_along_rmse_m)}</dd></div>
        <div><dt>{t("高速穿越 · 高度 RMSE 均值")}</dt><dd>{cm(tasks.race.tracking_height_rmse_m)}</dd></div>
        <div><dt>{t("高速穿越 · 位置 P95 均值")}</dt><dd>{cm(tasks.race.tracking_p95_m)}</dd></div>
        <div><dt>{t("高速穿越 · 位置峰值均值")}</dt><dd>{cm(tasks.race.tracking_peak_m)}</dd></div>
        <div><dt>{t("高速穿越 · 航向 RMSE 均值")}</dt><dd>{scoreValue(tasks.race.yaw_rmse_deg, '°')}</dd></div>
        <div><dt>{t("高速穿越 · 漏穿空间门回合")}</dt><dd>{count(tasks.race.missed_space_gates)} / {tasks.race.episodes}</dd></div>
      </>}
      {Object.entries(data.headings ?? {}).map(([mode,g]) => <div key={mode}>
        <dt>{tr(yawNames[mode as keyof HeadingStats])} {t("· 跟踪与穿越")}</dt><dd>{g.successes}/{g.episodes} {t("· 航向 RMSE")} {scoreValue(g.yaw_rmse_deg,'°')}</dd>
      </div>)}
    </dl>
  </section>
}

function IndependentReview({ review, id }: { review: RunDetail['precision_review']; id: string }) {
  const { value } = useApi<{ model: {
    step: number; checkpoint: string; screening_passed: boolean; unified: boolean
    stages: Record<string, { successes: number; episodes: number }>
  } | null }>(`/api/training/runs/${encodeURIComponent(id)}/reviewed-model`, 60000)
  const best = value?.model
  return <section className="run-subsection independent-review">
    <h3>{t("独立评估 ·")} {tr((best?.unified || review?.stages.C?.task_groups) && '各阶段最高档 · ')}{t("关闭探索")}</h3>
    {best && <div className="best-review">
      <strong>{tr(best.screening_passed ? '筛选最佳' : '筛选相对最佳')} · {count(best.step)} {t("步")}</strong>
      {courseStages.map(stage => <span key={stage}>{stage} {best.stages[stage].successes}/{best.stages[stage].episodes}</span>)}
      <details><summary>{t("选优依据")}</summary>
        <p>{t("先比较最弱阶段的成功数与三阶段总成功数。")}{tr(best.unified ?
          '同分时依次比较最弱任务、最弱航向、跑满数和精度。' : '同分时比较航向、跑满数、保持时长和位置误差。')}
          {tr(best.screening_passed ? ' 已通过筛选门槛，留出种子复验结果单独报告。' : ' 筛选结果低于验收门槛。')}</p>
        <code>{best.checkpoint}</code>
      </details>
      <a href="#simulation">{t("前往仿真页 →")}</a>
    </div>}
    {!review ? <p className="continuation-note">{t("尚无完整三阶段评估。训练窗口仅统计带探索的回合。")}</p> : <>
      <p className="continuation-note">{t("最近评估")} {count(review.step)} {t("步 · 完整航向范围 · 末段误差只统计跑满回合。先看综合成功数，再对照各航向表现与回报。")}</p>
      <div className="review-panels">
        {courseStages.map(stage => {
          const r = review.stages[stage]
          if (!r) return null
          const moving = movingEpisodes(r)
          const declines = headingDeclines(r.comparison?.heading_deltas)
          return <section key={stage}>
            <header><strong>{stage} · ±{r.yaw_limit_deg}°</strong><span>{t("成功")} {r.successes}/{r.episodes}</span></header>
            <dl>
              {r.tracking_passes != null && <div><dt>{t("途中通过 / 移动回合")}</dt><dd>{tr(moving ? r.tracking_passes+'/'+moving : '无移动样本')}</dd></div>}
              {r.hover_passes != null && <div><dt>{tr(r.task_groups ? '末段稳定（全部任务）' : '终点悬停')}</dt><dd>{r.hover_passes}/{r.episodes}</dd></div>}
              {Object.entries(r.task_groups ?? {}).map(([name, group]) =>
                <div key={name}><dt>{tr(missionNames[name as Mission])} {t("· 联合通过")}</dt>
                  <dd>{tr(group.episodes ? group.successes+'/'+group.episodes : '暂无样本')}</dd></div>)}
              {r.heading_modes && <HeadingResults groups={r.heading_modes} />}
              {r.mean_return != null && <div><dt>{t("平均回报")}</dt><dd>{tr(scoreValue(r.mean_return,'分'))}</dd></div>}
              <div><dt>{t("跑满")}</dt><dd>{r.completed}/{r.episodes}</dd></div>
              <div><dt>{t("末段位置误差")}</dt><dd>{r.completed && r.mean_steady_m_full != null ? readable(r.mean_steady_m_full * 1000)+' mm' : '—'}</dd></div>
              <div><dt>{t("末段航向误差")}</dt><dd>{r.completed && r.mean_yaw_deg_full != null ? readable(r.mean_yaw_deg_full)+'°' : '—'}</dd></div>
              <div><dt>{t("连续保持")}</dt><dd>{r.mean_hold_s == null ? '—' : readable(r.mean_hold_s)+' s'}</dd></div>
            </dl>
            {r.comparison?.return_up_success_down && <p className="form-feedback" role="status">
              {t("与")} {count(r.comparison.previous_step)} {t("步同种子评估相比，回报增加")} {r.comparison.return_delta.toFixed(2)} {t("分， 成功减少")} {-r.comparison.success_delta} {t("回合。")}</p>}
            {declines.length > 0 && r.comparison && <p className="form-feedback warning" role="status">
              {t("对比")} {count(r.comparison.previous_step)} {t("步相同航线，")}{declines.join('，')}。</p>}
            {r.tracking_gate_passes && r.tracking_windows != null && <details>
              <summary>{t("途中六项通过数")}</summary>
              <p>{t("移动段未完成")} {moving - r.tracking_windows} {t("条，单独统计。")}{tr(r.task_groups && '悬停和原地转向不计入移动回合。')}</p>
              <dl>{gateNames.map(key => <div key={key}>
                <dt>{tr(gateLabels[key])}</dt><dd>{r.tracking_windows ? r.tracking_gate_passes![key]+'/'+r.tracking_windows : '—'}</dd>
              </div>)}</dl>
            </details>}
            {r.gates && <details><summary>{t("末段分项通过数")}</summary>
              <dl>{precisionKeys.map(k => <div key={k}>
                <dt>{precisionTerms[k].label}</dt><dd>{r.gates[precisionTerms[k].gate]}/{r.episodes}</dd>
              </div>)}</dl>
            </details>}
          </section>
        })}
      </div>
    </>}
  </section>
}

export type TrainingView = 'training' | 'experiments' | 'evaluation'

function TrainingDetails({ run, active, action, continueFrom, retargetFrom, select, categories, groups, management, reload, recover, fork, view }: {
  run: RunDetail
  view: TrainingView
  active: string | null
  action: (action: TrainingAction) => Promise<void>
  continueFrom: (steps: number) => Promise<void>
  retargetFrom: (fields: RetargetRequest) => Promise<void>
  select: (id: string) => void
  categories: Grouping[]
  groups: Grouping[]
  management: boolean
  reload: () => void
  recover: (action: RecoveryAction) => Promise<void>
  fork: (request: ForkRequest) => Promise<void>
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState(view === 'experiments' ? 'manage' : 'overview')
  const workshop = useApi<{ run: { id: string; eta_s: number | null; steps_per_second: number | null } | null }>(
    view === 'training' && active === run.id ? '/api/workstation/status' : null, 10000)
  const speed = workshop.value?.run?.id === run.id ? workshop.value.run : null
  const [confirm, setConfirm] = useState<'trash' | 'purge' | null>(null)
  const [checkpointLimit, setCheckpointLimit] = useState(20)

  const v2 = run.goal_task_v2
  const snapshot = useFrozenConfiguration(management ? run.id : null)
  const scoring = rewardSummaryFrom(snapshot.value?.configuration?.reward_scoring)
  const returnCeiling = run.custom_hook ? undefined : scoring?.limits.episode_return_upper_bound
  const trashed = run.deleted_at != null
  const route = v2?.trajectory
  const strictTracking = Boolean(route?.tracking_rewards || v2?.unified)
  const progressEpisodes = useMemo(() => episodeHistory(run.metrics), [run.metrics])
  const segment = String(run.attempt_id)
  const attempt = run.attempts?.find(a => String(a.attempt_id) === segment)
  const needsHistory = route && attempt && run.metrics[0]?.step > attempt.start_step &&
    progressEpisodes.filter(e => e.segment === segment).length < rateWindow
  const history = useApi<{ episodes: EpisodeSample[] }>(needsHistory
    ? `${runRoot}/${encodeURIComponent(run.id)}/episodes?limit=${rateWindow + 2}` : null,
    active === run.id ? 5000 : undefined)
  const episodes = useMemo(() => history.value
    ? withEarlierEpisodes(progressEpisodes, history.value.episodes, run.attempt_id, run.step)
    : progressEpisodes, [progressEpisodes, history.value, run.attempt_id, run.step])
  const tracking = route && recentTrackingRates(episodes, run.attempt_id, strictTracking)
  const latestEpisode = episodes.at(-1)
  const positionRmse = latestEpisode?.position_rmse_m
  const currentSample = run.current_episode
  const unified = v2?.curriculum
  const curriculumWindow = run.curriculum_progress ?? run.metrics.reduce<CurriculumProgress | null>(
    (previous, point) => point.curriculum_progress ?? previous, null)
  const unifiedStage = currentSample?.course_stage ?? curriculumWindow?.stage ?? unified?.initial_stage
  const currentWindow = curriculumWindow?.stage === unifiedStage ? curriculumWindow : null
  const curriculumStage = run.metrics.reduce<number | undefined>((stage, point) =>
    point.curriculum_state?.stage ?? point.curriculum_stage ?? point.episodes?.at(-1)?.curriculum_stage ?? stage, (v2?.position_task ?? run.goal_task)?.stage)
  const stageIndex = unifiedStage ? courseStages.indexOf(unifiedStage) : (curriculumStage ?? 0) - 1
  const currentStage = (v2?.position_task ?? run.goal_task)?.stages[stageIndex]
  const episodeLength = v2?.max_episode_steps ?? run.max_episode_steps ?? run.goal_task?.max_episode_steps
  const controlHz = run.control_hz ?? scoring?.control_hz
  const increment = run.algo === 'ppo' ? run.ppo_n_steps : 1
  const migration = run.actor_initialization === 'legacy_ppo_actor'
  const speedStage = unifiedStage ?? currentSample?.speed_stage
  const currentSpeed = speedStage ? v2?.speed_curriculum.stages[courseStages.indexOf(speedStage)] : undefined
  const yawStage = unifiedStage ?? currentSample?.yaw_stage
  const currentYaw = currentSample?.yaw_limit_deg ?? currentWindow?.yaw_limit_deg ??
    (yawStage ? v2?.precision?.yaw_levels_deg[yawStage][0] ?? yawDegreesPerStage[courseStages.indexOf(yawStage)] : undefined)

  async function execute(command: TrainingAction | 'restore') {
    setPending(true)
    setError(null)
    try { await (command === 'restore' ? recover(command) : action(command)) } catch (failure) { setError(errorText(failure)) } finally { setPending(false) }
  }

  const isRunning = run.status === 'running' || run.status === 'starting'
  const canDelete = !['starting', 'running', 'pausing', 'stopping'].includes(run.status)
  const canResume = run.algo === 'ppo' && !trashed && ['paused', 'stopped', 'interrupted', 'failed'].includes(run.status) &&
    (run.continuation?.source_step === null || run.retarget?.source_step === null || run.fork?.ready === false ||
      run.checkpoints.some((checkpoint) => checkpoint.valid !== false && !checkpoint.error))
  const target = run.target_steps ?? 0
  const ratio = target > 0 ? Math.min(100, Math.max(0, run.step / target * 100)) : 0

  if (view === 'evaluation') return <section className="operation-panel train-details" aria-labelledby="run-detail-heading">
    <div className="operation-header"><div><h2 id="run-detail-heading">{runTitle(run)}</h2><div className="run-id">{run.id}</div></div></div>
    <SourceIdentity run={run} />
    {!trashed && run.algo === 'ppo' && <ModelExport runId={run.id} checkpoints={run.checkpoints} />}
    {v2?.unified && run.gear_review && <GearComparison data={run.gear_review} />}
    {v2?.precision ? <IndependentReview id={run.id} review={run.precision_review} />
      : <p className="section-empty">{t("此实验没有独立的精度评估记录。")}</p>}
  </section>

  return (
    <section className="operation-panel train-details" aria-labelledby="run-detail-heading">
      <div className="operation-header">
        <div><h2 id="run-detail-heading">{runTitle(run)}</h2>
          <div className="run-id">{run.id}</div></div>
        <span className={'job-status ' + run.status}>{tr(trashed ? run.purge_pending ? '清理中' : '回收站' : statusLabel[run.status] ?? '状态未知')}</span>
      </div>
      <SourceIdentity run={run} />
      <div className="train-progress">
        <div className="progress-label"><span>{tr(run.retarget ? '本次训练进度' : '训练进度')} · {ratio.toFixed(2)}%</span><strong data-testid="train-steps">{count(run.step)} <span>/ {count(run.target_steps)} {t("步")}{tr(run.continuation?.source_step === null && '（预计）')}</span></strong></div>
        <progress aria-label={t("训练进度")} value={ratio} max="100" />
        {active === run.id && view === 'training' && <div className="train-throughput">
          <span>{t("最近训练速度")} <b>{tr(speed?.steps_per_second == null ? '等待统计' : readable(speed.steps_per_second) + ' 步/秒')}</b></span>
          <span>{t("预计剩余")} <b>{tr(speed?.eta_s == null ? '等待统计' : durationLabel(speed.eta_s))}</b></span>
        </div>}
      </div>
      {run.algo === 'sac' && <p className="form-feedback neutral">{t("SAC 训练待完善。可查看历史记录、暂停或停止已有任务。")}</p>}
      <div className="job-actions run-actions">
        {!trashed && isRunning && <>
          <button className="action-button" type="button" disabled={pending || run.status === 'starting'} onClick={() => void execute('pause')}>{t("暂停")}</button>
          <button className="action-button" type="button" disabled={pending} onClick={() => void execute('stop')}>{t("停止")}</button>
        </>}
        {!trashed && run.status === 'paused' && <button className="action-button" type="button" disabled={pending} onClick={() => void execute('stop')}>{t("停止")}</button>}
        {canResume && <button className="action-button primary" type="button" disabled={pending || (active !== null && active !== run.id)} onClick={() => void execute('resume')}>{t("恢复原训练 · 继续原进度")}</button>}
        {management && (trashed ? <>
          <button className="action-button" type="button" disabled={pending || run.purge_pending} onClick={() => void execute('restore')}>{t("从回收站还原")}</button>
          <button className="action-button danger" type="button" disabled={pending || !!run.child_count} onClick={() => setConfirm('purge')}>
            {tr(run.purge_pending ? '重试永久删除' : '永久删除')}
          </button>
        </> : <button className="action-button" type="button" disabled={pending || !canDelete} onClick={() => setConfirm('trash')}>{t("移入回收站")}</button>)}
      </div>
      {view === 'experiments' && !trashed && run.algo === 'ppo' && <ModelExport runId={run.id} checkpoints={run.checkpoints} />}
      {management && !trashed && canDelete && run.algo === 'ppo' && increment && <ForkExperiment increment={increment} source={{ ...run, algo: run.algo }} active={active} categories={categories} groups={groups} create={fork} />}
      {!trashed && run.algo === 'ppo' && run.status === 'completed' && increment && run.continuation_candidate && <div className="training-branches">
        <ContinueTraining candidate={run.continuation_candidate} increment={increment} active={active} create={continueFrom} />
        {!v2 && !run.goal_task && run.target_position_m && <RetargetTraining candidate={run.continuation_candidate} sourceTarget={run.target_position_m} increment={increment} active={active} create={retargetFrom} />}
      </div>}
      {trashed && !!run.child_count && <p className="form-feedback warning" role="status">{t("仍有")} {run.child_count} {t("个子实验引用此实验。")}</p>}
      {confirm && <ConfirmRunAction run={run} statusLabel={statusLabel[run.status] ?? '状态未知'} mode={confirm}
        close={() => setConfirm(null)} action={() => recover(confirm)} />}
      {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
      {run.error && <p className="form-feedback error" role="alert">{tr(run.error)}</p>}
      {run.warning && <p className="form-feedback warning" role="status">{tr(run.warning)}</p>}
      {run.purge_error && <p className="form-feedback error" role="alert">{run.purge_error}</p>}
      <nav className="detail-tabs" aria-label={t("实验详情")}>
        {[
          ['overview', '训练监控'], ...(management ? [['configuration', '创建时配置']] : []),
          ...(v2 ? [['episodes', '回合数据']] : []), ['checkpoints', '检查点与恢复'],
          ...(management || run.continuation || run.retarget || run.continuation_candidate ? [['manage', '实验管理']] : []),
        ].map(([key, name]) => <button key={key} type="button" aria-pressed={key === tab}
          onClick={() => setTab(key)}>{tr(name)}</button>)}
      </nav>
      <div hidden={tab !== 'overview'}>
      {v2?.unified && <div className="monitor-kpis">
        <div><span>{t("课程档位")}</span><strong>{unifiedStage ?? '—'} · {currentSample?.speed_level != null ? currentSample.speed_level + 1
          : currentWindow?.speed_level != null ? currentWindow.speed_level + 1 : '—'}</strong><small>{t("当前训练")}</small></div>
        <div><span>{t("联合成功率")}</span><strong>{tr(ratioLabel(currentWindow?.sample_count ? currentWindow.success_count / currentWindow.sample_count * 100 : null))}</strong><small>{t("同档课程窗口")}</small></div>
        <div><span>{t("悬停与恢复")}</span><strong>{tr(ratioLabel(currentWindow?.task_groups?.hover?.success_rate != null ? currentWindow.task_groups.hover.success_rate * 100 : null))}</strong><small>{t("同档课程窗口")}</small></div>
        <div><span>{t("高速穿越成功率")}</span><strong>{tr(ratioLabel(currentWindow?.task_groups?.race?.success_rate != null ? currentWindow.task_groups.race.success_rate * 100 : null))}</strong><small>{t("同档课程窗口")}</small></div>
        <div><span>{t("高速位置 RMSE")}</span><strong>{readable(run.gear_review?.tasks.race?.tracking_rmse_m) + ' m'}</strong><small>{t("独立同档诊断 ·")} {count(run.gear_review?.step)} {t("步")}</small></div>
        <div><span>{t("高速航向 RMSE")}</span><strong>{readable(run.gear_review?.tasks.race?.yaw_rmse_deg) + '°'}</strong><small>{t("独立同档诊断 ·")} {count(run.gear_review?.step)} {t("步")}</small></div>
      </div>}
      {tab === 'overview' && <div className={v2?.unified ? 'training-overview-grid' : undefined}>
        <TrainingCharts runId={run.id} active={active === run.id} v2={v2} goal={!!run.goal_task}
        episodes={episodes} resources={run.resources} ceiling={returnCeiling}
        resumeMarkers={run.attempts?.flatMap((item, index) => [
          ...(index > 0 && item.restored_from ? [{ x: item.start_step, label: '恢复训练', segment: String(item.attempt_id) }] : []),
          ...(item.end_step != null && ['paused', 'stopped', 'interrupted'].includes(item.status)
            ? [{ x: item.end_step, label: statusLabel[item.status] }] : []),
        ]) ?? []} />
        {v2?.unified && <CourseTimeline runId={run.id} active={active === run.id} />}
      </div>}
      {v2?.unified && unified && unifiedStage && <FlightProgress settings={v2.unified} course={unified}
        stage={unifiedStage} sample={currentSample} progress={currentWindow} dimensions={run.contract?.observation_dimensions} />}
      {(v2 || run.goal_task) && <div className="performance-caption">
        <span>{t("本次运行 · 带探索 · 最近")} {rateWindow} {t("个已结束回合")}</span>
        <details>
          <summary>{t("判定口径")}</summary>
          <p>{t("从本次启动或恢复后开始统计，未满")} {rateWindow} {t("个回合时按已结束的回合计算。")}</p>
          {route && <p>{tr(strictTracking
            ? '途中位置须同时通过 RMSE、P95、峰值和定时航点，途中航向须同时通过 RMSE 和峰值。'
            : '此版本仅记录途中位置 RMSE 和峰值的联合判定，未记录途中航向判定。')}
            {t("移动段未完成计为未通过。")}{tr(v2?.unified && '静止任务不计入途中精度分母。')}</p>}
          <p>{t("末段须跑满回合，按最后 100 步的平均位置误差")}{tr(v2 && '和平均绝对航向误差分别')}{t("判定。回合上限不足 100 步时取全回合。")}</p>
        </details>
      </div>}
      <div className={'resource-grid performance-grid' + (route ? ' trajectory-performance' : '')}>
        <div><span>{t("最近回合回报")}</span><strong>{run.latest_return?.toFixed(2) ?? '—'}</strong></div>
        {(v2 || run.goal_task) && <div><span>{t("任务成功率")}</span><strong>{tr(ratioLabel(run.task_success_rate))}</strong></div>}
        {tracking && <>
          <div className="in-flight"><span>{t("途中位置精度通过率")}</span><strong>{tr(ratioLabel(tracking.position))}</strong></div>
          <div className="in-flight"><span>{t("途中航向精度通过率")}</span><strong>{tr(strictTracking ? ratioLabel(tracking.yaw) : '未记录')}</strong></div>
        </>}
        {(v2 || run.goal_task) && <div><span>{t("末段位置精度通过率")}</span><strong>{tr(ratioLabel(run.position_success_rate))}</strong></div>}
        {v2 && <div><span>{t("末段航向精度通过率")}</span><strong>{tr(ratioLabel(run.yaw_success_rate))}</strong></div>}
      </div>
      {history.error && <p className="continuation-note">{t("历史回合读取失败，途中通过率仅统计已加载的回合。")}</p>}
      <dl className="run-facts mission-facts">
        {v2 ? <>
          <div><dt>{t("任务与算法")}</dt><dd>{tr(v2.unified ? "全程统一 Actor" : v2.trajectory?.motion ? "随机轨迹与动态航向" : v2.trajectory ? "连续轨迹跟踪" : "位置与航向 v2")} · {tr(run.contract?.observation_dimensions && `${run.contract.observation_dimensions} 维 · `)}{tr(algorithmName(run.algo))}</dd></div>
          {unified && !v2.unified && <>
            <div><dt>{t("当前统一课程阶段")}</dt><dd>{unifiedStage} / {unified.max_stage}</dd></div>
            {currentWindow?.heading_modes && <HeadingResults groups={currentWindow.heading_modes} />}
            {currentWindow?.heading_modes && currentWindow.sample_count === unified.window_episodes &&
              Object.values(currentWindow.heading_modes).some(group => !group.passed) &&
              <div><dt>{t("未满足分组条件")}</dt><dd>{(Object.keys(yawNames) as (keyof HeadingStats)[])
                .filter(mode => currentWindow.heading_modes?.[mode]?.passed === false)
                .map(mode => yawNames[mode]).join('、')}</dd></div>}
            <div><dt>{t("课程统计窗口")}</dt><dd>{count(currentWindow?.sample_count ?? 0)} / {count(unified.window_episodes)} {t("回合 · 成功")} {count(currentWindow?.success_count ?? 0)} {t("次")}</dd></div>
            <div><dt>{t("课程晋级门槛")}</dt><dd>{t("任务成功率严格高于")} {scoreValue(unified.success_threshold * 100, '%')}</dd></div>
          </>}
          {v2.trajectory?.motion && <>
            {v2.trajectory.stages[0].shape === 'weave-v1' && <div><dt>{t("三维随机换向 · 高度振幅")}</dt>
              <dd>{v2.trajectory.stages.map((leg,i)=>'ABC'[i]+' ±'+leg.height_amplitude_m+' m').join(' · ')}</dd></div>}
            <div><dt>{t("当前航向模式")}</dt><dd>{tr(currentSample?.yaw_mode ? yawNames[currentSample.yaw_mode] : '等待回合')}</dd></div>
            {v2.unified ? <div><dt>{t("控制方式")}</dt><dd>{t("全程统一 Actor · 无补偿")}</dd></div> :
              <div><dt>{t("静止指令悬停保护")}</dt><dd>{tr(v2.trajectory.motion.hold_anchor ? '已启用' : '关闭')}</dd></div>}
            {!v2.unified && <div><dt>{t("各航向最低占比 / 成功率")}</dt><dd>{scoreValue(100 * v2.trajectory.motion.mode_min_fraction,'%')} / {scoreValue(100 * v2.trajectory.motion.mode_success_floor,'%')}</dd></div>}
          </>}
          {!v2.trajectory?.motion && currentStage && <div><dt>{t("当前目标位置范围")}</dt><dd><TargetRanges values={currentStage.target_range_m} /></dd></div>}
          {currentYaw !== undefined && !v2.unified && <div><dt>{tr(v2.trajectory?.motion ? '回合起始航向差范围' : '当前航向范围')}</dt><dd>{t("相对初始航向 ±")}{currentYaw}°</dd></div>}
          {currentSpeed && <div><dt>{t("初始速度扰动上限")}</dt><dd>{currentSpeed.max_speed_m_s} {t("m/s · 水平")} {currentSpeed.max_horizontal_m_s} {t("· 垂直")} {currentSpeed.max_vertical_m_s}</dd></div>}
        </> : run.goal_task ? <>
          <div><dt>{t("当前课程阶段")}</dt><dd>{curriculumStage} / {run.goal_task.max_stage}</dd></div>
          {currentStage && <div><dt>{t("当前目标范围")}</dt><dd><TargetRanges values={currentStage.target_range_m} /></dd></div>}
          {latestEpisode?.target_position_m && <div><dt>{t("最近回合目标")}</dt><dd><Position value={latestEpisode.target_position_m} decimals={3} /></dd></div>}
          <div><dt>{t("Actor 初始化")}</dt><dd>{tr(migration ? '迁移固定目标 PPO 策略' : '从零训练')}</dd></div>
        </> : run.target_position_m && <div><dt>{t("悬停目标（X, Y, Z）")}</dt><dd><Position value={run.target_position_m} /></dd></div>}
        <div><dt>{tr(v2?.unified ? '回合安全上限' : '单回合最大步数')}</dt><dd>{tr(episodeLength && controlHz ? `${count(episodeLength)} 步 · ${count(episodeLength / controlHz)} 秒（${count(controlHz)} Hz）` : '未记录')}</dd></div>
        {run.category_name && <div><dt>{t("分类")}</dt><dd>{run.category_name}</dd></div>}
        {run.group_name && <div><dt>{t("实验系列")}</dt><dd>{run.group_name}</dd></div>}
        {run.algo === 'ppo' && <div><dt>{t("每轮采样（n_steps）")}</dt><dd>{count(run.ppo_n_steps)} {t("步 · 批大小")} {count(run.batch_size)}</dd></div>}
        {v2?.trajectory && <><div><dt>{t("最近回合途中 RMSE")}</dt><dd>{latestEpisode?.tracking_rmse_m == null ? '—' : latestEpisode.tracking_rmse_m.toFixed(3)+' m'}</dd></div>
          {strictTracking && <>
            <div><dt>{t("最近回合途中六项验收")}</dt><dd>{tr(latestEpisode ? latestEpisode.tracking_gate_results === undefined ? '本回合无移动段' : gateSummary(latestEpisode.tracking_gate_results) : '等待首回合')}</dd></div>
            <div><dt>{t("途中位置 RMSE / P95 / 峰值门槛")}</dt><dd>{v2.trajectory.rmse_m} / {v2.trajectory.p95_m} / {v2.trajectory.peak_m} m</dd></div>
            <div><dt>{t("航点容差 · 航向 RMSE / 峰值门槛")}</dt><dd>{v2.trajectory.waypoint_m} m · {v2.trajectory.yaw_rmse_deg}° / {v2.trajectory.yaw_peak_deg}°</dd></div>
          </>}
          {v2.unified && latestEpisode?.task_kind && <div><dt>{t("最近回合任务")}</dt><dd>{tr(missionNames[latestEpisode.task_kind])}
            {tr(latestEpisode.space_gates != null && latestEpisode.space_gates > 0 && ' · 按序穿门 ' + (latestEpisode.passed_space_gates ?? '—') + '/' + latestEpisode.space_gates)}</dd></div>}
          <div><dt>{t("航线 /")} {tr(strictTracking ? '途中六项' : '途中位置')} {t("/ 终点")}</dt><dd>{[latestEpisode?.route_completed, latestEpisode?.tracking_precision_success, latestEpisode?.hover_success].map(x=>x == null ? '—' : x ? '通过' : '未通过').join(' / ')}</dd></div></>}
        {positionRmse != null && Number.isFinite(positionRmse) && <div><dt>{t("最近回合位置 RMSE")}</dt><dd>{positionRmse.toFixed(3)} m</dd></div>}
        {latestEpisode?.steady_state_error_m != null && <div><dt>{t("最近回合稳态位置误差")}</dt><dd>{readable(latestEpisode.steady_state_error_m * 1000)} mm</dd></div>}
      </dl>
      <div className="resource-grid">
        <div><span>{t("CPU 使用率")}</span><strong>{run.cpu_percent == null ? '—' : `${run.cpu_percent.toFixed(1)}%`}</strong></div>
        <div><span>{t("常驻内存")}</span><strong>{memory(run.rss_bytes)}</strong></div>
        <div><span>{t("峰值内存")}</span><strong>{memory(run.peak_rss_bytes)}</strong></div>
        <div><span>{t("产物空间")}</span><strong>{memory(run.artifact_bytes)}</strong></div>
      </div>

      <p className="evaluation-link"><a href="#evaluation">{t("查看模型评估 →")}</a></p>
      </div>
      <div hidden={tab !== 'configuration'}>
      {management && <FrozenConfiguration inherited={run.fork?.weight_initialization === 'weights'} snapshot={snapshot} recent={v2?.precision ? recentRewards(episodes) : null} />}
      </div>
      <div hidden={tab !== 'episodes'}>
      {v2 && currentSample && <EpisodeFacts sample={currentSample} heading={t("当前回合采样")} controlHz={controlHz} />}
      {management && v2 && <EpisodeHistory id={run.id} />}
      {v2 && !currentSample && <p className="section-empty">{t("暂无正在进行的回合。")}</p>}
      </div>
      <div hidden={tab !== 'manage'}>
      {management && !trashed && <RunProperties run={run} categories={categories} groups={groups} reload={reload} />}
      {run.continuation && <ContinuationLineage continuation={run.continuation} status={run.status} select={select} />}
      {run.retarget && <RetargetLineage retarget={run.retarget} status={run.status} select={select} migration={migration} />}
      {run.fork && <section className="continuation-panel">
        <h3>{t("Fork 来源")}</h3>
        <dl className="run-facts">
          <div><dt>{t("来源实验")}</dt><dd><button type="button" className="run-link" onClick={() => select(run.fork!.source_run_id)}>{run.fork.source_run_id}</button></dd></div>
          <div><dt>{t("来源检查点")}</dt><dd><code>{run.fork.source_checkpoint_id}</code></dd></div>
          <div><dt>{t("初始化")}</dt><dd>{tr(run.fork.weight_initialization === 'weights' ? '继承兼容权重' : '全新权重')}</dd></div>
          {run.fork.changes?.reference_initialization && <div><dt>{t("预判输入权重初始化")}</dt>
            <dd><code>{run.fork.changes.reference_initialization}</code> {t("· 仅首次采样前应用")}</dd></div>}
          {run.fork.source_model_sha256 && <div><dt>{t("来源模型 SHA-256")}</dt><dd><code>{run.fork.source_model_sha256}</code></dd></div>}
        </dl>
      </section>}


      </div>
      <div hidden={tab !== 'checkpoints'}>
      <div className="checkpoint-section">
        <h3>{t("检查点")}</h3>
        {run.checkpoints.length === 0 ? <div className="section-empty">{t("尚未保存检查点。")}</div> :
          <ul className="checkpoint-list">
            {[...run.checkpoints].sort((a, b) => b.step - a.step).slice(0, checkpointLimit).map((checkpoint) => (
              <li key={checkpoint.path}>
                <div><strong>{count(checkpoint.step)} {t("步")}</strong><span>{tr(checkpoint.valid === false || checkpoint.error ? '校验失败' : '已保存')}</span></div>
                <code title={checkpoint.error ?? checkpoint.path}>{checkpoint.path}</code><small>{memory(checkpoint.bytes)}</small>
              </li>
            ))}
          </ul>}
        {checkpointLimit < run.checkpoints.length && <button className="action-button more-checkpoints" type="button"
          onClick={() => setCheckpointLimit((previous) => previous + 20)}>{t("显示更多检查点（")}{checkpointLimit} / {run.checkpoints.length}）</button>}
      </div>
      {!!run.attempts?.length && <details className="training-advanced attempt-list">
        <summary>{t("运行与恢复记录")}</summary>
        <ul className="checkpoint-list">
          {run.attempts.map((attempt) => <li key={attempt.attempt_id}>
            <div><strong>{tr(statusLabel[attempt.status] ?? '状态未知')}</strong><span>{count(attempt.start_step)} → {count(attempt.end_step)} {t("步")}</span></div>
            <code title={attempt.restored_from ?? ''}>{tr(attempt.restored_from ?? '首次运行')}</code>
          </li>)}
        </ul>
      </details>}
      </div>
    </section>
  )
}

function durationLabel(seconds: number) {
  const minutes = Math.ceil(seconds / 60)
  const days = Math.floor(minutes / 1440)
  const hours = Math.floor(minutes / 60) % 24
  return [days && days + ' 天', hours && hours + ' 小时', (minutes % 60) + ' 分钟'].filter(Boolean).join(' ')
}

function ratioLabel(ratio: number | null | undefined) {
  return ratio == null ? '—' : `${ratio.toFixed(1)}%`
}

function algorithmName(algo: Algorithm | null) {
  return algo?.toUpperCase() ?? '算法未记录'
}

function SourceIdentity({ run }: { run: RunDetail }) {
  if (run.algo !== 'ppo') return null
  const measured = run.custom_hook ? run.metrics.flatMap(point => point.episodes ?? []).at(-1) : null
  return <div className="training-source-name">
    {tr(run.task_version ?? '历史任务')} · {run.contract?.observation_dimensions ?? 17} {t("维 ·")} {run.net_arch?.join(' × ')}
    {run.custom_hook && <p>{t("训练扩展")} {run.custom_hook.name} · SHA-256 <code>{run.custom_hook.sha256}</code> {t("· 使用冻结代码")}</p>}
    {measured?.custom_metrics && <dl className="run-facts">
      <div><dt>{t("最近回合内置回报")}</dt><dd>{measured.builtin_return?.toFixed(3)}</dd></div>
      {Object.entries(measured.custom_metrics).map(([key, value]) =>
        <div key={key}><dt>{key} · {t("回合均值")}</dt><dd>{value.toPrecision(5)}</dd></div>)}
    </dl>}
  </div>
}

function runTitle(run: RunSummary) {
  return run.display_name || t(run.goal_task_v2?.unified ? unifiedFlightTitle(run.contract?.observation_dimensions) : run.goal_task_v2?.trajectory ? '连续轨迹跟踪 PPO' : run.goal_task_v2 ? `位置与航向 ${algorithmName(run.algo)} v2` :
    run.goal_task ? '目标条件 PPO' : algorithmName(run.algo))
}

export function TrainingConsole({ view = 'training' }: { view?: TrainingView }) {
  const [picker, setPicker] = useState(false)
  const showHistory = view !== 'training'
  const isEvaluation = view === 'evaluation'
  const title = view === 'training' ? '训练中心' : isEvaluation ? '模型评估' : '实验管理'
  const [filters, setFilters] = useState<RunFilters>(initialFilters)
  const catalog = useApi<{ runs: RunSummary[]; active: string | null }>(runsQuery(filters), showHistory ? 5000 : 3000)
  const categoryData = useApi<{ categories: Grouping[] }>('/api/training/categories')
  const groupData = useApi<{ groups: Grouping[] }>('/api/training/groups')
  const categories = categoryData.value?.categories ?? []
  const groups = groupData.value?.groups ?? []
  const management = Boolean(categoryData.value && groupData.value)
  const [selected, setSelected] = useState<string | null>(null)
  const active = catalog.value?.active ?? null
  const runs = catalog.value?.runs ?? []
  const id = selected ?? (active !== null && runs.some((run) => run.id === active) ? active : runs[0]?.id ?? null)
  const path = id === null ? null : `${runRoot}/${encodeURIComponent(id)}`
  const detail = useApi<RunDetail>(path, !isEvaluation && id === active ? 1500 : undefined)

  function showCreated(run: RunSummary) {
    setFilters(initialFilters)
    setSelected(run.id)
    setPicker(false)
    catalog.reload()
  }

  async function create(fields: Record<string, unknown>) {
    showCreated(await post<RunSummary>(runRoot, fields))
  }

  function reload() {
    catalog.reload()
    detail.reload()
  }

  async function act(action: TrainingAction) {
    if (!path) return
    await post(`${path}/actions/${action}`)
    reload()
  }

  async function recover(action: RecoveryAction) {
    if (!path || id === null) return
    await post(`${path}/${action}`, action === 'purge' ? { confirmation: id } : {})
    setSelected(null)
    reload()
  }

  async function continueFrom(steps: number) {
    if (!path) return
    showCreated(await post<RunDetail>(`${path}/continue`, { additional_steps: steps }))
  }

  async function retargetFrom(fields: RetargetRequest) {
    if (!path) return
    showCreated(await post<RunDetail>(`${path}/retarget`, fields))
  }

  async function fork(request: ForkRequest) {
    if (!path) return
    showCreated(await post<RunDetail>(`${path}/fork`, request))
  }

  return (
    <main className="workbench training-workspace">
      <div className="page-heading"><h1>{tr(title)}</h1>
        {view === 'training' && filters.scope !== 'trash' && <div className="training-start-options">
          <button type="button" className="action-button" aria-expanded={picker} onClick={() => setPicker(!picker)}>{t("使用已有参数继续训练")}</button>
          <TrainingForm active={active} create={create} categories={categories} groups={groups} management={management} /></div>}
      </div>
      {picker && view === 'training' && <section className="training-origin">
        <label>{t("选择来源实验")}<select value={id ?? ''} onChange={e => setSelected(e.target.value)}>
          {runs.filter(r => r.algo === 'ppo' && !r.deleted_at).map(r => <option key={r.id} value={r.id}>
            {r.task_version} · {r.contract?.observation_dimensions ?? 17} {t("维 ·")} {runTitle(r)} · {count(r.step)} {t("步 ·")} {tr(statusLabel[r.status])} · {r.id}
          </option>)}
        </select></label>
        <p>{t("恢复原训练 · 保留进度，跑完原计划。完成后可从检查点续训，追加步数。")}</p>
        <p>{t("派生新实验 · 自选检查点，继承兼容权重，重新初始化优化器，从第 0 步起算。")}</p>
        {active && <button type="button" className="run-link" onClick={() => setSelected(active)}>{t("查看正在运行的实验")}</button>}
        {!runs.some(r => r.algo === 'ppo') && <p>{t("暂无可选的 PPO 训练。")}</p>}
      </section>}
      {catalog.error && <p className="form-feedback error" role="alert">{tr(catalog.error)}</p>}
      <div className={'training-layout' + (showHistory ? '' : ' training-layout-monitor')}>
          {showHistory && <section className="operation-panel train-history" aria-labelledby="training-history">
            <h2 id="training-history">{t("训练记录")}</h2>
            {management && !isEvaluation && <>
              <RunFilterFields value={filters} update={(next) => { setFilters(next); setSelected(null) }}
                categories={categories} groups={groups} />
              <GroupingManagement categories={categories} groups={groups} reload={() => { categoryData.reload(); groupData.reload(); reload() }} />
            </>}
            {runs.length ? <ul className="run-list">
              {runs.map((run) => <li key={run.id}>
                <button className="run-row" type="button" aria-pressed={id === run.id} onClick={() => setSelected(run.id)}>
                  <span>
                    <strong>{runTitle(run)}</strong>
                    {run.goal_task_v2?.unified && run.display_name && <small className="flight-caption">{tr(unifiedFlightTitle(run.contract?.observation_dimensions))}</small>}
                    <small>{run.task_version} · {run.contract?.observation_dimensions ?? 17} {t("维 ·")} {tr(algorithmName(run.algo))} · {count(run.step)} {t("步")}{tr(run.actor_initialization === 'legacy_ppo_actor' && ' · 迁移 Actor')}</small>
                    {(run.category_name || run.group_name) && <small>{[run.category_name, run.group_name].filter(Boolean).join(' · ')}</small>}
                    {run.latest_return != null && <small>{t("回报")} {run.latest_return.toFixed(2)} {t("· 近")} {rateWindow} {t("回合成功率")} {tr(ratioLabel(run.task_success_rate))}</small>}
                    {(run.position_success_rate != null || run.yaw_success_rate != null) &&
                      <small>{t("末段位置精度")} {tr(ratioLabel(run.position_success_rate))} {t("· 末段航向精度")} {tr(ratioLabel(run.yaw_success_rate))}</small>}
                    <small className="run-row-id" title={run.id}>{run.id}</small>
                  </span>
                  <span className={'job-status ' + run.status}>{tr(run.deleted_at != null ? '回收站' : statusLabel[run.status] ?? '状态未知')}</span>
                </button>
              </li>)}
            </ul> : <div className="section-empty">{tr(catalog.value ? filters.scope === 'trash' ? '回收站为空。' : '没有匹配的训练记录。' : '正在加载训练记录…')}</div>}
          </section>}
        <div className="train-main">
          {detail.error && <p className="form-feedback error" role="alert">{tr(detail.error)}</p>}
          {detail.value ? <TrainingDetails key={view + detail.value.id} view={view} run={detail.value} active={active} action={act} continueFrom={continueFrom}
            retargetFrom={retargetFrom} select={setSelected} categories={categories} groups={groups}
            management={management} reload={reload} recover={recover} fork={fork} /> :
            <section className="operation-panel train-awaiting"><h2>{t("训练详情")}</h2><p>{tr(id ? '正在加载训练详情…' : showHistory ? '选择训练以查看进度与检查点。' : '暂无训练，使用上方按钮创建实验。')}</p></section>}
        </div>
      </div>
    </main>
  )
}
