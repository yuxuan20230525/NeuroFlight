import { t, tr } from './i18n.ts'
import { errorText, useApi } from './api.ts'
import { courseStages, type CourseStage } from './trainingTaskV2.ts'
import { previewRoute, routeName, shapeNames, type RouteDefaults, type Shape } from './trajectory.ts'
import { activeOptions, modelLabel, modelNumber, modelOptions, testSeed } from './previewOptions.ts'
import type { LivePolicy, PreviewModel, PreviewOptions } from './previewOptions.ts'

const steps = (step: number) => step.toLocaleString('zh-CN') + ' 步'

type Props = {
  policy: LivePolicy
  models: PreviewModel[]
  oldestFirst: boolean
  toggleSort: () => void
  busy: boolean
  stopped: boolean
  finished: boolean
  currentSeed?: number
  change: (value: PreviewOptions) => void
  onError: (message: string) => void
}

export function SimulationPicker({ policy, models, busy, stopped, finished, currentSeed, change, onError, oldestFirst, toggleSort }: Props) {
  const model = models.find(m => m.run_id === policy.run_id)
  const hover = models.find(m => m.kind === 'hover')
  const stage = policy.stage
  const options = activeOptions(policy)
  const active = policy.trajectory
  const unified = active?.version === 'unified-actor-v1'
  const legacy = !unified && !active?.motion
  const defaults = useApi<RouteDefaults>(legacy ? '/api/training/trajectory/defaults' : null)
  const route = active ?? defaults.value?.trajectory
  const stageIndex = courseStages.indexOf(stage)
  const leg = route?.stages[stageIndex]
  const presets = model?.presets[stage] ?? []
  const preset = presets.find(p => p.id === policy.preset)
  const selection = policy.selection
  const selected = model?.[selection]
  const updated = selected && (selected.checkpoint !== policy.checkpoint || selected.model_sha256 !== policy.model_sha256)
  const frozen = policy.fixed_seed != null
  const best = model?.best
  const guidance = route?.guidance ?? defaults.value?.trajectory.guidance
  const key = !active ? 'baseline' : unified ? policy.preset ?? 'default' : leg?.shape

  function applyLegacy(shape: Shape, length: number, height?: number, compensate?: boolean) {
    const horizon = active ? policy.max_episode_steps : defaults.value?.max_episode_steps
    if (!route || !horizon) return
    try {
      const edit = previewRoute(route, horizon, stageIndex, shape, length, height)
      if (guidance && compensate !== undefined) edit.trajectory.guidance = { ...guidance, enabled: compensate }
      change({ ...options, source: 'trajectory', route: edit })
    } catch (error) { onError(errorText(error)) }
  }

  function chooseRoute(value: string) {
    if (value === 'baseline' && hover) {
      change({ ...modelOptions(hover, stage, policy), reuse_model: model?.kind === 'hover' })
    } else if (unified) {
      change({ ...options, preset: value === 'default' ? undefined : value })
    } else if (leg) applyLegacy(value as Shape, leg.segment_steps)
  }

  function chooseStage(next: CourseStage) {
    const compatible = model?.presets[next].some(item => item.id === policy.preset)
    change({ ...options, stage: next, preset: compatible ? options.preset : undefined })
  }

  return <section className="sim-picker" aria-label={t("轨迹跟踪设置")}>
    <div className="sim-inputs">
      <div className="model-list">
        <div><label htmlFor="sim-model">{t("训练模型")}</label>
          <button type="button" onClick={toggleSort} title={t("按训练创建时间切换排序")}>
            {tr(oldestFirst ? '最早在前 ↑' : '最新在前 ↓')}
          </button>
        </div>
        <select id="sim-model" title={model && modelLabel(model)} disabled={busy || !models.length} value={policy.run_id}
          onChange={e => {
            const next = models.find(m => m.run_id === e.target.value)
            if (next) change(modelOptions(next, stage, policy))
          }}>
          {!model && <option value={policy.run_id}>{tr(models.length ? policy.run_id : '正在读取模型…')}</option>}
          {models.map(m => <option key={m.run_id} value={m.run_id}>{tr(modelLabel(m))}</option>)}
        </select>
      </div>
      <label>{t("检查点")}
        <select disabled={busy || !model} value={updated ? 'loaded' : selection}
          onChange={e => change({ ...options, reuse_model: false, selection: e.target.value as 'latest' | 'best' })}>
          {updated && <option value="loaded" disabled>{t("已加载 ·")} {steps(policy.step)}</option>}
          <option value="best" disabled={!best}>{t("评估最佳")}{tr(best ? ' · ' + steps(best.step) : ' · 暂无完整评估')}</option>
          {model?.latest && <option value="latest">{t("最新有效 ·")} {steps(model.latest.step)}</option>}
        </select>
      </label>
      <label>{t("预览航线")}
        <select value={key ?? ''} disabled={busy || !model || (legacy && !defaults.value)}
          onChange={e => chooseRoute(e.target.value)}>
          {unified ? <>
            <option value="default">{t("原航线 · 三维随机换向")}</option>
            {presets.map(p => <option key={p.id} value={p.id}>{tr(p.label)}</option>)}
          </> : active?.motion && leg ? <option value={leg.shape}>{tr(routeName(leg.shape))}</option>
            : (defaults.value?.shapes ?? Object.keys(shapeNames) as Shape[]).map(s =>
              <option key={s} value={s}>{tr(routeName(s))}</option>)}
          {hover && <optgroup label={t("悬停基线")}><option value="baseline">{t("最佳模型 · 定点悬停")} {modelNumber(hover)}</option></optgroup>}
        </select>
      </label>
      <label>{t("课程阶段")}
        <select value={stage} disabled={busy || !model} onChange={e => chooseStage(e.target.value as CourseStage)}>
          {courseStages.map(s => <option key={s}>{s}</option>)}
        </select>
      </label>
    </div>
    <div className="sim-settings">
      <div className="sim-hint">
        {model && <strong>{modelNumber(model)} · {model.task_version && model.task_version + ' · '}{model.dimensions} {t("维")}</strong>}
        {tr(preset?.description ?? (unified ? '三维随机换向，使用本阶段最高档。' :
          !active ? '定点悬停基线，可切换到历史航线。' : leg && routeName(leg.shape)))}
      </div>
      <form className="freeze-test" onSubmit={e => {
        e.preventDefault()
        const value = String(new FormData(e.currentTarget).get('test_seed') ?? '')
        try { change({ ...options, seed: testSeed(value, currentSeed) }) }
        catch (error) { onError(errorText(error)) }
      }}>
        {frozen ? <>
          <strong>{t("已冻结 · 种子")} {policy.fixed_seed}</strong>
          <button type="button" className="action-button" disabled={busy}
            onClick={() => change({ ...options, seed: undefined })}>{t("解除冻结")}</button>
        </> : <>
          <label>{t("测试种子")}<input name="test_seed" type="number" min="0" max="4294967295" step="1"
            placeholder={tr(currentSeed != null ? String(currentSeed) : '输入种子')} disabled={busy}
            aria-label={t("测试种子")} title={t("留空使用画面中的回合种子")} /></label>
          <button type="submit" className="action-button" disabled={busy || !model}
            title={t("锁定当前模型和种子，从头运行一次并保留终帧")}>{t("冻结测试")}</button>
        </>}
      </form>
    </div>
    {active && !unified && leg && <div className="route-picker">
      {legacy && guidance && <label className="guidance-toggle"><input type="checkbox" name="preview_guidance"
        checked={guidance.enabled} disabled={busy}
        onChange={e => applyLegacy(leg.shape, leg.segment_steps, undefined, e.target.checked)} />
        {t("速度补偿")}</label>}
      <form className="route-timing" onSubmit={e => {
        e.preventDefault()
        const form = new FormData(e.currentTarget)
        applyLegacy(leg.shape, Number(form.get('preview_steps')), form.has('preview_height') ? Number(form.get('preview_height')) : undefined)
      }}>
        {leg.shape === 'weave-v1' && <label>{t("高度振幅（m）")}<input name="preview_height"
          type="number" required min={0} step="any" defaultValue={leg.height_amplitude_m} disabled={busy} /></label>}
        <label>{t("每段步数")}<input name="preview_steps" type="number" required min={active.motion ? 10 : 4} step={1}
          defaultValue={leg.segment_steps} disabled={busy} /></label>
        <button type="submit" className="action-button" disabled={busy}>{t("应用预览")}</button>
        <button type="button" className="action-button" disabled={busy}
          onClick={() => change({ ...options, route: undefined })}>{t("恢复原航线")}</button>
      </form>
      <span>{t("仅改预览")}{tr(active.motion && ' · 各阶段同步调整时长')}
        {guidance?.enabled && <b> {t("· 前向")} {guidance.forward_s} {t("s · 侧向")} {guidance.lateral_s} {t("s · 偏移 ≤")} {guidance.max_offset_m} m</b>}</span>
    </div>}
    <div className="sim-evidence">
      {selection === 'best' && best && !updated ? <>
        <span>{t("本实验独立评估")}</span>
        {courseStages.map(s => <b key={s}>{s} {best.stages[s].successes}/{best.stages[s].episodes}</b>)}
        <span className={best.screening_passed ? 'screen-pass' : 'screen-warn'}>
          {tr(best.screening_passed ? '通过筛选' : '相对最佳 · 未通过全部标准')}
        </span>
      </> : <span>{tr(selection === 'latest' ? '最新有效检查点' : '已加载的评估检查点')}
        {tr(model && !best && ' · 暂无完整的三阶段评估')}</span>}
      {updated && !frozen && <button className="action-button" type="button" disabled={busy}
        onClick={() => change({ ...options, reuse_model: false })}>{t("加载新检查点")}</button>}
      {frozen && <span>{tr(finished ? '已保留终帧' : stopped ? '启动后按原样重跑' : '固定权重与初态，单回合结束后停留')}</span>}
      {defaults.error && <span role="alert">{tr(defaults.error)}</span>}
    </div>
  </section>
}
