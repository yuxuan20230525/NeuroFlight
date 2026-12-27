import { t, tr } from './i18n.ts'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { errorText, post, useApi } from './api.ts'
import { getPreferences } from './preferences.ts'
import { revisionOption, type Catalog, type RevisionRef, type SceneConfig, type VehicleConfig } from './configuration.ts'
import { GoalTaskFields, goalTaskFromForm, positionTaskFromForm, type GoalTask } from './GoalTaskFields.tsx'
import { goalTaskV2FromForm, isUnifiedGoalTask, type GoalTaskV2 } from './trainingTaskV2.ts'
import { GoalV2TaskFields } from './GoalV2TaskFields.tsx'
import { TrainingNetwork } from './TrainingNetwork.tsx'
import { getDimensions, type Network, type TaskDirectory } from './trainingPresets.ts'
import { UnifiedFlight } from './UnifiedFlight.tsx'
import { flightFromForm, type FlightPreview } from './flightTask.ts'
import { trajectoryFromForm, type RouteDefaults } from './trajectory.ts'
import { hasScoringWeights } from './trainingScoring.ts'
import { MetadataFields, metadataFromForm } from './RunOrganization.tsx'
import type { Grouping } from './trainingManagement.ts'

const maxSteps = 4294967295
const wizardSteps = ['基本信息', '网络与学习参数', '任务与课程', '奖励与判定', '资源与检查点', '确认'] as const

function count(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toLocaleString('zh-CN')
}

function restoreRef(raw: FormDataEntryValue | null): RevisionRef | null {
  if (!raw) return null
  const [id, revision] = JSON.parse(String(raw))
  return { id, revision }
}

type TrainingFormProps = {
  active: string | null
  create: (fields: Record<string, unknown>) => Promise<void>
  categories: Grouping[]
  groups: Grouping[]
  management: boolean
}

export function TrainingForm(props: TrainingFormProps) {
  const [open, setOpen] = useState(() => location.hash === '#training/new')
  useEffect(() => {
    if (location.hash === '#training/new') history.replaceState(null, '', '#training')
  }, [])
  return <>
    <button type="button" className="action-button primary launch-training" aria-haspopup="dialog"
      onClick={() => setOpen(true)}>{t("新建训练")}</button>
    {open && <TrainingDraft {...props} dismiss={() => setOpen(false)} />}
  </>
}

function TrainingDraft({ active, create, categories, groups, management, dismiss }: TrainingFormProps & { dismiss: () => void }) {
  const [preferences] = useState(getPreferences)
  const [dirty, setDirty] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)
  const wizardForm = useRef<HTMLFormElement>(null)
  const [step, setStep] = useState(0)
  const [values, setValues] = useState<FormData | null>(null)
  const presets = useApi<{ control_hz: number; network_limits: { layers: number[]; width: number[] } }>('/api/training/presets')
  const catalog = useApi<TaskDirectory>('/api/training/tasks')
  const [version, setVersion] = useState<string | null>(null)
  const preset = catalog.value && [...catalog.value.tasks, ...(catalog.value.experiments ?? [])].find(t => t.version === (version ?? catalog.value?.default))
  const [edited, setEdited] = useState<Network | null>(null)
  const network = edited ?? preset
  const rollout = network?.hyperparameters.n_steps
  const taskMode = preset?.mode
  const dimensions = preset ? getDimensions(preset, values) : null
  const algo = 'ppo'
  const [enteredSteps, setEnteredSteps] = useState<string | null>(null)
  const [cpuThreads, setCpuThreads] = useState(String(preferences.cpuThreads))
  const [selectedVehicle, setSelectedVehicle] = useState('')
  const [selectedScene, setSelectedScene] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const vehicles = useApi<Catalog<VehicleConfig>>('/api/config/vehicle')
  const scenes = useApi<Catalog<SceneConfig>>('/api/config/scene')
  const defaults = useApi<GoalTask>('/api/training/goal-task/defaults')
  const flight = taskMode === 'flight'
  const flights = useApi<FlightPreview>(flight && preset ? '/api/training/unified/defaults?task_version=' + preset.version : null)
  const steps = enteredSteps ?? String(preset?.steps ?? '')
  const vehicleRevision = selectedVehicle
  const sceneRevision = selectedScene
  const tracking = taskMode === 'trajectory' || taskMode === 'motion'
  const routes = useApi<RouteDefaults>(tracking ? '/api/training/trajectory/defaults' + (taskMode === 'motion' ? '?motion=true' : '') : null)
  const v2Mode = taskMode !== 'goal'
  const scoringEnabled = v2Mode
  const v2Defaults = useApi<GoalTaskV2>('/api/training/goal-task/defaults?version=v2&algo=ppo')
  const availableV2 = isUnifiedGoalTask(v2Defaults.value) ? v2Defaults.value : null
  const currentDefaults = v2Mode ? v2Defaults : defaults
  const configurationError = catalog.error ?? flights.error ?? (tracking ? routes.error : null) ?? presets.error ?? (flight ? null : currentDefaults.error) ??
    (catalog.value && !preset ? '未找到任务版本。' :
      !flight && v2Mode && v2Defaults.value && !availableV2 ? '服务未提供统一课程配置。' :
      !flight && scoringEnabled && availableV2 && !hasScoringWeights(availableV2.scoring) ? '服务未提供默认评分设置。' : null)
  const missingDefaults = !preset || !network || (flight && !flights.value) || (tracking && !routes.value) || !presets.value || Boolean(configurationError) || (!flight && !(v2Mode ? availableV2 : defaults.value))

  useEffect(() => { dialog.current?.showModal() }, [])

  function requestClose() {
    if (!pending && (!dirty || window.confirm(t('放弃本次未提交的训练配置？')))) dialog.current?.close()
  }

  function validateThrough(last: number) {
    const form = wizardForm.current
    if (!form) return false
    for (const input of form.querySelectorAll<HTMLInputElement | HTMLSelectElement>('input,select,textarea')) {
      const origin = input.closest<HTMLElement>('[data-wizard-step]')
      if (!origin || Number(origin.dataset.wizardStep) > last || input.validity.valid) continue
      setStep(Number(origin.dataset.wizardStep))
      for (let details = input.closest('details'); details; details = details.parentElement?.closest('details') ?? null) details.open = true
      requestAnimationFrame(() => input.reportValidity())
      return false
    }
    return true
  }

  function navigate(next: number) {
    if (next > step && (missingDefaults || !validateThrough(next - 1))) return
    setStep(next)
    if (wizardForm.current) setValues(new FormData(wizardForm.current))
    dialog.current?.scrollTo({ top: 0 })
    wizardForm.current?.querySelectorAll('.training-form-body, .wizard-layout').forEach(node => node.scrollTo({ top: 0 }))
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (step < wizardSteps.length - 1) {
      navigate(step + 1)
      return
    }
    if (!preset || !network || pending || active || missingDefaults || !validateThrough(step)) return
    const form = new FormData(event.currentTarget)
    setPending(true)
    setError(null)
    try {
      const fields = {
        algo, steps: Number(form.get('steps')), seed: Number(form.get('seed')), cpu_threads: Number(cpuThreads),
        ...(management ? { metadata: metadataFromForm(form) } : {}),
        checkpoint_interval: Number(form.get('checkpoint')),
        vehicle: restoreRef(vehicleRevision), scene: restoreRef(sceneRevision),
        task_version: preset.version, reference_initialization: 'fresh',
        reference_observation_version: preset.reference_observation_version,
        net_arch: network.net_arch, algorithm_overrides: network.hyperparameters,
        ...(form.get('hook_id') ? { hook_id: form.get('hook_id') } : {}),
        ...(flight && flights.value ? {goal_task_v2: flightFromForm(form, flights.value.draft)} : v2Mode && availableV2 ? {
          goal_task_v2: {
            ...goalTaskV2FromForm(form, positionTaskFromForm(form), availableV2.curriculum, availableV2.precision),
            ...(tracking && routes.value ? { trajectory: trajectoryFromForm(form, routes.value.trajectory) } : {}),
          },
        } : { goal_task: goalTaskFromForm(form) }),
      }
      await post('/api/training/validate', fields)
      await create(fields)
      dialog.current?.close()
    } catch (failure) {
      setError(errorText(failure))
    } finally {
      setPending(false)
    }
  }

  return (
    <dialog ref={dialog} className="operation-panel train-form-panel" aria-labelledby="new-training"
      data-unsaved={dirty} onClose={dismiss} onCancel={event => { event.preventDefault(); requestClose() }}>
      <header className="dialog-heading">
        <h2 id="new-training">{t("新建训练")}</h2>
        <button className="dialog-close" type="button" aria-label={t("关闭新建训练")} disabled={pending}
          onClick={requestClose}>×</button>
      </header>
      <nav className="wizard-steps" aria-label={t("新建训练步骤")}>
        {wizardSteps.map((title, index) => <button type="button" key={title} aria-current={index === step ? 'step' : undefined}
          onClick={() => navigate(index)}>{tr(title)}</button>)}
      </nav>
      <form className="typed-form training-wizard" ref={wizardForm} data-step={step} noValidate
        onInput={event => { setDirty(true); setValues(new FormData(event.currentTarget)) }} onSubmit={event => void submit(event)}>
        <div className="wizard-layout">
        <div className="training-form-body">
        <div className="wizard-section" data-wizard-step={0}>
        <fieldset className="task-basics">
        <legend>{t("训练参数")}</legend>
        <div className="training-preset">
          <label>{t("算法")}<select name="algo" defaultValue={algo}>
            <option value="ppo">PPO</option><option value="sac" disabled>{t("SAC（待完善）")}</option>
          </select></label>
          <label title="total_timesteps">{t("总训练步数")}<input name="steps" type="number" min={rollout}
            max={maxSteps} step={rollout} value={steps}
            onChange={event => setEnteredSteps(event.currentTarget.value)} required /></label>
          <label>{t("随机种子")}<input name="seed" type="number" min={0} max={4294967295} defaultValue={preferences.seed} required /></label>
        </div>
        <label>{t("训练任务")}<select name="task-mode" value={preset?.version ?? ''}
          onChange={event => { setVersion(event.target.value); setValues(null); setEdited(null); setDirty(true); setError(null) }}>
          {catalog.value?.tasks.map(task => <option key={task.version} value={task.version}>
            {task.version} · {tr(task.name)} · {task === preset ? dimensions : task.dimensions} {t("维")}{tr(task.version === catalog.value?.default ? ' · 最新' : '')}
          </option>)}
          {catalog.value?.experiments && <optgroup label={t('实验性输入对照')}>
            {catalog.value.experiments.map(task => <option key={task.version} value={task.version}>
              {task.version} · {tr(task.name)} · {task.dimensions} {t('维')}
            </option>)}
          </optgroup>}
        </select></label>
        </fieldset>
        {management && <details className="training-advanced goal-options">
          <summary>{t("实验名称与归类")}</summary>
          <MetadataFields categories={categories} groups={groups} />
        </details>}
        </div>
        <section className="wizard-section" data-wizard-step={1}>
          <h3>{t("网络与学习参数")}</h3>
          {preset && dimensions && network && presets.value && <TrainingNetwork key={preset.version} preset={preset}
            inputs={dimensions} network={network} limits={presets.value.network_limits}
            update={value => { setEdited(value); setDirty(true) }} />}
        </section>
        {missingDefaults ? null : flight && flights.value ? <UnifiedFlight key={preset?.version} wizard defaults={flights.value} title={tr(preset?.name)}
          vehicle={restoreRef(vehicleRevision)} scene={restoreRef(sceneRevision)} /> : v2Mode && availableV2 ? <>
          <GoalV2TaskFields wizard key={preset?.version} defaults={tracking && routes.value ?
            {...availableV2, trajectory: routes.value.trajectory, max_episode_steps: routes.value.max_episode_steps} : availableV2} scoringEnabled={scoringEnabled} controlHz={presets.value?.control_hz}
          vehicle={restoreRef(selectedVehicle)} scene={restoreRef(selectedScene)} /></> :
          defaults.value && <GoalTaskFields wizard defaults={defaults.value} />}
        <div className="wizard-section" data-wizard-step={4}>
        <div className="form-columns">
        <label>{t("机型修订")}<select name="vehicle" value={selectedVehicle} onChange={(event) => setSelectedVehicle(event.currentTarget.value)}>
          <option value="">{t("默认 X500")}</option>
          {vehicles.value?.revisions.map((revision) => <option key={revisionOption(revision)} value={revisionOption(revision)}>{revision.name} {t("· 修订")} {revision.revision}</option>)}
        </select></label>
        <label>{t("场景修订")}<select name="scene" value={selectedScene} onChange={(event) => setSelectedScene(event.currentTarget.value)}>
          <option value="">{t("默认场景")}</option>
          {scenes.value?.revisions.map((revision) => <option key={revisionOption(revision)} value={revisionOption(revision)}>{revision.name} {t("· 修订")} {revision.revision}</option>)}
        </select></label>
        </div>
        {(vehicles.error || scenes.error) && <p className="form-feedback warning" role="status">
          {t("无法加载已保存配置修订。")}
          <button className="run-link continuation-jump" type="button" onClick={() => { vehicles.reload(); scenes.reload() }}>{t("重试")}</button>
        </p>}
        <fieldset className="training-advanced">
          <legend>{t("资源与检查点")}</legend>
          <div className="form-columns">
            <label>{t("CPU 线程")}<input name="threads" type="number" min={1} max={4} value={cpuThreads} onChange={(event) => setCpuThreads(event.target.value)} required /></label>
            <label>{t("保存间隔（步）")}<input name="checkpoint" type="number" min={rollout} step={rollout} max={maxSteps} defaultValue={preferences.checkpointInterval} required /></label>
          </div>
        </fieldset>
        </div>
        <section className="wizard-section" data-wizard-step={5}>
          <h3>{t("确认训练配置")}</h3>
          <p>{t("核对摘要后启动训练。训练记录会保存提交的完整配置。")}</p>
          <p>{t("本机 PyBullet DIRECT")}</p>
        </section>
        </div>
        <aside className="wizard-summary" aria-label={t("配置摘要")}>
          <h3>{t("配置摘要")}</h3>
          <dl className="run-facts">
            <div><dt>{t("算法")}</dt><dd>{algo.toUpperCase()}</dd></div>
            <div><dt>{t("任务")}</dt><dd>{preset?.version} · {tr(preset?.name)}</dd></div>
            <div><dt>{t("初始化")}</dt><dd>{t("随机权重 · 第 0 步")}</dd></div>
            <div><dt>{t("观测")}</dt><dd>{dimensions} {t("维")}</dd></div>
            <div><dt>{t("隐藏层")}</dt><dd>{network?.net_arch.join(' × ')}</dd></div>
            <div><dt>{t("学习率")}</dt><dd>{network?.hyperparameters.learning_rate}</dd></div>
            <div><dt>{t("每轮采样步数")}</dt><dd>{rollout}</dd></div>
            <div><dt>{t("批大小")}</dt><dd>{network?.hyperparameters.batch_size}</dd></div>
            <div><dt>{t("更新轮数")}</dt><dd>{network?.hyperparameters.n_epochs}</dd></div>
            {!!values?.get('hook_id') && <div><dt>{t("训练扩展")}</dt><dd>{String(values.get('hook_id'))}</dd></div>}
            <div><dt>{t("总训练步数")}</dt><dd>{count(steps === '' ? null : Number(steps))}</dd></div>
            <div><dt>{t("随机种子")}</dt><dd>{values?.get('seed')?.toString() ?? preferences.seed}</dd></div>
            <div><dt>{t("回合上限")}</dt><dd>{count(Number(values?.get(flight ? 'flight.max_episode_steps' : 'max_episode_steps')
              ?? (flight ? flights.value?.draft.max_episode_steps : tracking ? routes.value?.max_episode_steps
                : v2Mode ? availableV2?.max_episode_steps : defaults.value?.max_episode_steps) ?? NaN))}</dd></div>
            <div><dt>{t("CPU 线程")}</dt><dd>{count(cpuThreads === '' ? null : Number(cpuThreads))}</dd></div>
            <div><dt>{t("检查点间隔")}</dt><dd>{count(Number(values?.get('checkpoint') ?? preferences.checkpointInterval))} {t("步")}</dd></div>
            <div><dt>{t("机型")}</dt><dd>{vehicles.value?.revisions.find(item => revisionOption(item) === vehicleRevision)?.name ?? t("默认 X500")}</dd></div>
            <div><dt>{t("场景")}</dt><dd>{scenes.value?.revisions.find(item => revisionOption(item) === sceneRevision)?.name ?? t("默认场景")}</dd></div>
          </dl>
        </aside>
        </div>
        <footer className="dialog-footer">
          {missingDefaults ? <p className="form-feedback" role={configurationError ? 'alert' : 'status'}>
            {tr(configurationError ?? '正在读取任务默认配置…')}
            {configurationError && <button type="button" className="run-link" onClick={() => {
              catalog.reload(); presets.reload(); currentDefaults.reload(); routes.reload(); flights.reload()
            }}>{t("重试")}</button>}
          </p> : error ? <p className="form-feedback error" role="alert">{tr(error)}</p> :
            <span className="continuation-note">{tr(active ? '已有任务正在训练，可先编辑配置。' : '仅在本机 PyBullet DIRECT 中训练')}</span>}
          {step > 0 && <button className="action-button" type="button" disabled={pending} onClick={() => navigate(step - 1)}>{t("上一步")}</button>}
          <button className="action-button primary" type="submit"
            disabled={pending || missingDefaults || (step === wizardSteps.length - 1 && active !== null)}>
            {tr(step < wizardSteps.length - 1 ? '下一步' : pending ? '正在提交…' : '开始训练')}
          </button>
        </footer>
      </form>
    </dialog>
  )
}
