import { t, tr } from './i18n.ts'
import { trajectoryFromForm, type RouteDefaults } from './trajectory.ts'
import { HookSelector } from './TrainingNetwork.tsx'
import { useState } from 'react'
import type { FormEvent } from 'react'
import { errorText, useApi } from './api.ts'
import { GoalV2TaskFields, SuccessV2Fields, UnifiedCurriculumFields } from './GoalV2TaskFields.tsx'
import { positionTaskFromForm } from './GoalTaskFields.tsx'
import { MetadataFields, metadataFromForm } from './RunOrganization.tsx'
import { checkpointId, forkTaskChanges, parseForkOverrides } from './trainingManagement.ts'
import type { ForkRequest, Grouping, RunMetadata } from './trainingManagement.ts'
import { goalTaskV2FromForm, isUnifiedGoalTask, precisionFromForm, readFormNumber, scoringFromForm, successV2FromForm, unifiedCurriculumFromForm } from './trainingTaskV2.ts'
import type { GoalTaskV2 } from './trainingTaskV2.ts'

type Candidate = { step: number; path: string; valid?: boolean; error?: string | null }
type Source = RunMetadata & {
  id: string
  algo: 'ppo' | 'sac'
  goal_task_v2?: GoalTaskV2 | null
  control_hz?: number
  contract?: { observation_contract_version?: string }
  checkpoints: Candidate[]
  custom_hook?: { name: string; sha256: string } | null
}

export function ForkExperiment({ source, increment, active, categories, groups, create }: {
  source: Source
  increment: number
  active: string | null
  categories: Grouping[]
  groups: Grouping[]
  create: (request: ForkRequest) => Promise<void>
}) {
  const [open, setOpen] = useState(false)
  const [mode, setMode] = useState<'source' | 'v2'>('source')
  const [initialization, setInitialization] = useState<'auto' | 'weights' | 'fresh'>('weights')
  const [preview, setPreview] = useState<ForkRequest | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const unified = Boolean(source.goal_task_v2?.unified)
  const [track, setTrack] = useState(!unified && Boolean(source.goal_task_v2?.trajectory))
  const [checkpoint, setCheckpoint] = useState('')
  const models = useApi<{models: {run_id:string; best?: {checkpoint:string; step:number} | null; latest?: {checkpoint:string; step:number} | null}[]}>(open ? '/api/preview/models' : null)
  const model = models.value?.models.find(entry => entry.run_id === source.id)
  const best = model?.best
  const latest = model?.latest
  const [motionFork, setMotionFork] = useState(false)
  const motionRoutes = useApi<RouteDefaults>(open && motionFork ? '/api/training/trajectory/defaults?motion=true' : null)
  const routes = useApi<RouteDefaults>(open && track ? '/api/training/trajectory/defaults' : null)
  const expansions = useApi<{unified_expansions: Record<string,{dimensions:number;changes:Record<string,string>}>}>(
    open && source.goal_task_v2?.unified ? '/api/training/presets' : null)
  const expansion = expansions.value?.unified_expansions?.[source.contract?.observation_contract_version ?? '']
  const storedRoute = source.goal_task_v2?.trajectory
  const randomRoute = motionRoutes.value?.trajectory
  const routeConfig = motionFork && storedRoute?.tracking_rewards
    ? (randomRoute?.tracking_rewards ? {
        ...storedRoute,
        tracking_rewards: { ...randomRoute.tracking_rewards, ...storedRoute.tracking_rewards },
      } : undefined)
    : motionFork ? (randomRoute?.motion ? {
    ...randomRoute, ...(storedRoute?.stages[0].shape==='weave-v1' ? {stages:storedRoute.stages} : {}),
    motion: { ...randomRoute.motion, hold_anchor: initialization !== 'fresh' && (storedRoute?.motion?.hold_anchor ?? true) }
  } : undefined) : storedRoute?.guidance ? storedRoute : routes.value && {
    ...routes.value.trajectory, ...storedRoute,
  }
  const ppo = source.algo === 'ppo'
  const needsDefaults = !source.goal_task_v2?.curriculum || (ppo && !source.goal_task_v2.scoring)
  const defaults = useApi<GoalTaskV2>(open && needsDefaults
    ? `/api/training/goal-task/defaults?version=v2&algo=${source.algo}` : null)
  const availableV2 = isUnifiedGoalTask(defaults.value) ? defaults.value : null
  const sourceCourse = source.goal_task_v2?.curriculum ?? availableV2?.curriculum
  const sourceScoring = ppo ? source.goal_task_v2?.scoring ?? availableV2?.scoring : undefined
  const crossVersion = mode === 'v2' && !source.goal_task_v2
  const candidates = source.checkpoints.filter((value) => value.valid !== false && !value.error)
  if (!candidates.length) return null

  function review(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setPreview(null)
    setError(null)
    try {
      const reference = checkpointId(String(form.get('checkpoint_id')).trim())
      if (!candidates.some((checkpoint) => checkpointId(checkpoint.path) === reference)) throw new Error('请选择可用的来源检查点。')
      if ((crossVersion || source.goal_task_v2) && !sourceCourse) throw new Error('无法读取统一课程配置。')
      const scoring = scoringFromForm(form)
      const selectedV2 = crossVersion && availableV2 ?
        goalTaskV2FromForm(form, positionTaskFromForm(form), availableV2.curriculum, availableV2.precision) :
        !unified && source.goal_task_v2 && sourceCourse ? {
          ...source.goal_task_v2, yaw_weight: readFormNumber(form, 'yaw_weight'),
          ...(source.goal_task_v2.precision ? { precision: precisionFromForm(form, source.goal_task_v2.precision) } : {}),
          ...(scoring ? { scoring } : {}), ...successV2FromForm(form), curriculum: unifiedCurriculumFromForm(form, sourceCourse),
        } : null
      if (track && !routeConfig) throw new Error('请先加载轨迹设置。')
      if (track && selectedV2 && routeConfig) selectedV2.trajectory = trajectoryFromForm(form, routeConfig)
      const overrides = parseForkOverrides(String(form.get('overrides') ?? ''))
      const taskChanges = unified ? {} : forkTaskChanges(source.goal_task_v2 ?? null, selectedV2, availableV2?.curriculum, availableV2?.scoring)
      if ('goal_task_v2' in overrides && 'goal_task_v2' in taskChanges) {
        throw new Error('请在表单或高级配置中选择一种方式编辑 v2 任务。')
      }
      const expand = form.has('expand_observation') && expansion
      if (expand && (initialization === 'fresh' || 'reference_initialization' in overrides || 'reference_observation_version' in overrides))
        throw new Error('扩维需要继承权重，请取消全新权重或重复的高级配置。')
      const changes = { ...overrides, ...taskChanges, ...(expand ? expand.changes : {}) }
      const weightInitialization = expand ? 'weights' : crossVersion ? 'fresh' : initialization === 'auto' ? undefined : initialization
      const seed = form.get('seed') === '' ? null : readFormNumber(form, 'seed')
      setPreview({
        checkpoint_id: reference, steps: readFormNumber(form, 'steps'), seed,
        weight_initialization: weightInitialization,
        inherit_curriculum_stage: Boolean(source.goal_task_v2 && form.has('inherit_course')),
        changes, metadata: metadataFromForm(form),
        ...(form.get('hook_id') ? { hook_id: String(form.get('hook_id')) } : {}),
      })
    } catch (failure) {
      setError(errorText(failure))
    }
  }

  async function submit() {
    if (!preview || busy || active !== null) return
    setBusy(true)
    setError(null)
    try { await create(preview) } catch (failure) { setError(errorText(failure)) } finally { setBusy(false) }
  }

  return <details className="training-advanced organization-settings" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>{t("继承权重创建新实验 · 自选检查点，从 0 步开始")}</summary>
    <form className="typed-form fork-form" onChange={() => setPreview(null)} onSubmit={review} onInvalid={(event) => {
      if (!(event.target instanceof Element)) return
      for (let panel = event.target.closest('details'); panel; panel = panel.parentElement?.closest('details') ?? null) panel.open = true
    }}>
      <div className="job-actions">
        <button type="button" className="action-button" disabled={!best} onClick={() => {
          if (best) { setCheckpoint(checkpointId(best.checkpoint)); setPreview(null) }
        }}>{t("独立评估最佳")} {tr(best ? best.step.toLocaleString() : '· 暂无')}</button>
        <button type="button" className="action-button" onClick={() => {
          setCheckpoint(checkpointId(latest?.checkpoint ?? candidates[0].path)); setPreview(null)
        }}>{tr(latest ? '最新有效' : '最新候选')} {(latest?.step ?? candidates[0].step).toLocaleString()}</button>
      </div>
      <label>{t("来源检查点编号")}
        <input name="checkpoint_id" list={`fork-checkpoints-${source.id}`} value={checkpoint || checkpointId(candidates[0].path)} onChange={e => setCheckpoint(e.target.value)} required />
        <datalist id={`fork-checkpoints-${source.id}`}>
          {candidates.slice(0, 50).map((checkpoint) => <option key={checkpoint.path} value={checkpointId(checkpoint.path)}
            label={tr(`${checkpoint.step.toLocaleString('zh-CN')} 步`)} />)}
        </datalist>
      </label>
      <div className="form-columns">
        <label>{t("新实验训练步数")}<input name="steps" type="number" min={increment} max={4294967295} step={increment} defaultValue={102400} required /></label>
        <label>{t("新随机种子")}<input name="seed" type="number" min={0} max={4294967295} step={1} placeholder={t("自动生成")} /></label>
      </div>
      <MetadataFields run={{ category_id: source.category_id, group_id: source.group_id }} categories={categories} groups={groups} />
      {!source.goal_task_v2 && availableV2 && <label>{t("控制任务")}<select value={mode} onChange={(event) => {
        setMode(event.currentTarget.value as 'source' | 'v2')
        setPreview(null)
      }}>
        <option value="source">{t("沿用来源任务")}</option><option value="v2">{t("位置与航向控制 v2")}</option>
      </select></label>}
      {expansion && <label className="inline-check"><input name="expand_observation" type="checkbox" />
        {t("从此检查点继承权重，扩展为")} {expansion.dimensions} {t("维预判控制")}</label>}
      <label>{t("权重初始方式")}<select name="initialization" disabled={crossVersion} value={crossVersion ? 'fresh' : initialization}
        onChange={(event) => setInitialization(event.currentTarget.value as typeof initialization)}>
        <option value="auto">{t("按契约自动选择")}</option><option value="weights">{t("继承兼容权重")}</option><option value="fresh">{t("全新权重")}</option>
      </select></label>
      {unified && <>
        <label className="inline-check"><input name="inherit_course" type="checkbox" />{t("继承来源的课程阶段")}</label>
        <p className="continuation-note">{t("沿用统一 Actor 任务与机型。统计窗口清空，默认从 A 开始。优化器重新初始化。")}</p>
      </>}
      {source.goal_task_v2 && !unified && <>
        <label className="inline-check"><input name="inherit_course" type="checkbox" />{t("继承来源的课程阶段")}</label>
        <p className="continuation-note">{t("新实验使用统一课程，统计窗口从空开始，默认从 A 阶段开始。")}</p>
        {ppo && source.goal_task_v2.precision && track && storedRoute?.tracking_rewards?.yaw_mse == null &&
          <label className="inline-check"><input type="checkbox" checked={motionFork} onChange={e=>setMotionFork(e.target.checked)} />{tr(storedRoute?.tracking_rewards
            ? '启用 v4 位置与航向均方扣分，保留原航线和门槛' : '升级为三维随机换向 · 途中六项验收与奖惩（23 维）')}</label>}
        {motionFork && track && <p className="continuation-note">{t("同为 23 维时继承兼容网络权重，扩维迁移时重新初始化价值网络。优化器重新建立。全新训练不启用悬停保护。")}</p>}
        {sourceCourse ? <UnifiedCurriculumFields motion={!!routeConfig?.motion} defaults={sourceCourse} precision={source.goal_task_v2.precision} /> :
          <p className="form-feedback" role="status">
            {tr(defaults.error ?? (defaults.value ? '服务未提供统一课程配置。' : '正在读取统一课程配置…'))}
            {(defaults.error || defaults.value) && <button type="button" className="run-link continuation-jump" onClick={defaults.reload}>{t("重试")}</button>}
          </p>}
        {ppo && source.goal_task_v2.precision && !source.goal_task_v2.trajectory &&
          <label className="inline-check"><input type="checkbox" checked={track} onChange={e=>setTrack(e.target.checked)} />{t("派生连续轨迹跟踪任务")}</label>}
        {track && !routeConfig && <p>{tr(motionRoutes.error ?? routes.error ?? '正在加载航线…')} <button type="button" onClick={motionFork ? motionRoutes.reload : routes.reload}>{t("重试")}</button></p>}
        <SuccessV2Fields key={String(track && !!routeConfig)+String(motionFork)+initialization} defaults={track && routeConfig ? {
          ...source.goal_task_v2, trajectory: routeConfig,
          max_episode_steps: motionFork && !storedRoute?.tracking_rewards
            ? motionRoutes.value!.max_episode_steps
            : storedRoute ? source.goal_task_v2.max_episode_steps : routes.value!.max_episode_steps,
        } : source.goal_task_v2} controlHz={source.control_hz} scoring={sourceScoring} />
        {ppo && !sourceScoring && <p className="form-feedback" role="status">
          {tr(defaults.error ?? (defaults.value ? '服务未提供默认评分设置。' : '正在读取默认评分设置…'))}
          {defaults.error && <button type="button" className="run-link continuation-jump" onClick={defaults.reload}>{t("重试")}</button>}
        </p>}
      </>}
      {crossVersion && availableV2 && <GoalV2TaskFields defaults={availableV2} scoringEnabled={ppo} controlHz={source.control_hz} />}
      {ppo && open && <HookSelector inherited={!!source.custom_hook} />}
      <details className="training-advanced">
        <summary>{t("高级配置调整")}</summary>
        <label>{t("配置字段（JSON）")}<textarea name="overrides" rows={4} placeholder="{}" /></label>
      </details>
      <div className="job-actions"><button type="submit" className="action-button" disabled={busy || (Boolean(source.goal_task_v2) && !sourceCourse) || (ppo && Boolean(source.goal_task_v2 || crossVersion) && !sourceScoring)}>{t("查看配置差异")}</button></div>
    </form>
    {preview && <div className="fork-review">
      <h3>{t("新实验配置差异")}</h3>
      <p>{t("来源检查点")} <code>{preview.checkpoint_id}</code></p>
      {preview.hook_id && <p>{t("训练扩展")} <code>{preview.hook_id}</code></p>}
      <p className="continuation-note">{tr(preview.weight_initialization === 'weights' ? '继承兼容权重' : preview.weight_initialization === 'fresh' ? '全新权重' : '按契约自动选择权重')} {t("· 从第 0 步开始 ·")} {preview.steps.toLocaleString('zh-CN')} {t("步")}</p>
      <pre className="run-json">{JSON.stringify({ seed: preview.seed ?? '自动生成', ...preview.changes }, null, 2)}</pre>
      <div className="job-actions">
        <button type="button" className="action-button primary" disabled={busy || active !== null} onClick={() => void submit()}>
          {tr(busy ? '正在创建…' : '确认创建实验')}
        </button>
      </div>
      {active !== null && <p className="form-feedback neutral">{t("已有训练任务正在占用运行槽。")}</p>}
    </div>}
    {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
  </details>
}
