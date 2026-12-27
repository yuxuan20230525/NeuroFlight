import { t, tr } from './i18n.ts'
import { useState } from 'react'

const axes = ['X', 'Y', 'Z'] as const

type AxisRanges = [[number, number], [number, number], [number, number]]

export const stageRanges = {
  target_range_m: '目标位置范围（米，世界坐标）',
  initial_offset_range_m: '初始位置范围（米，相对目标）',
  initial_rpy_offset_range_rad: '初始姿态偏移（弧度，Roll / Pitch / Yaw）',
  initial_linear_velocity_range_m_s: '初始线速度（米/秒，世界坐标）',
  initial_angular_velocity_range_rad_s: '初始角速度（弧度/秒，机体坐标）',
} satisfies Record<string, string>

export const arrivalFields = {
  position_m: '位置误差（米）',
  linear_speed_m_s: '线速度（米/秒）',
  tilt_deg: '倾角（度）',
  angular_speed_rad_s: '角速度（弧度/秒）',
  hold_s: '悬停判定时长（秒）',
} satisfies Record<string, string>

const curriculumFields = {
  success_threshold: '推进成功率（0–1）',
  window_episodes: '统计窗口（回合）',
} satisfies Record<string, string>

// These keys come from the versioned goal task defaults served by the backend.
const rangeKeys = Object.keys(stageRanges) as (keyof typeof stageRanges)[]
const v2RangeKeys = rangeKeys.filter((key) => key !== 'initial_linear_velocity_range_m_s')
const arrivalKeys = Object.keys(arrivalFields) as (keyof typeof arrivalFields)[]
const curriculumKeys = Object.keys(curriculumFields) as (keyof typeof curriculumFields)[]
const stageLabels = ['局部位置控制', '扩大位置范围', '复杂初始状态']

export type GoalTask = {
  max_episode_steps: number
  stage: number
  max_stage: number
  stages: Record<keyof typeof stageRanges, AxisRanges>[]
  arrival: Record<keyof typeof arrivalFields, number>
  curriculum: Record<keyof typeof curriculumFields, number>
  reward?: Record<string, number>
}

type PositionStage = Omit<GoalTask['stages'][number], 'initial_linear_velocity_range_m_s'> &
  Partial<Pick<GoalTask['stages'][number], 'initial_linear_velocity_range_m_s'>>
export type PositionTask = { stages: PositionStage[] } & Partial<Omit<GoalTask, 'stages'>>

function formNumber(form: FormData, name: string): number {
  const raw = form.get(name)
  return typeof raw === 'string' && raw.trim() !== '' ? Number(raw) : NaN
}

function readNumbers<Key extends string>(form: FormData, keys: Key[], prefix: string): Record<Key, number> {
  return Object.fromEntries(keys.map((key) => [key, formNumber(form, `${prefix}-${key}`)])) as Record<Key, number>
}

function rangesFromForm<Key extends keyof typeof stageRanges>(form: FormData, keys: Key[]): Record<Key, AxisRanges>[] {
  return stageLabels.map((_, stage) => Object.fromEntries(keys.map((key) => {
    const rows = axes.map((axis) => (['min', 'max'] as const).map((edge) =>
      formNumber(form, `${stage}-${key}-${axis}-${edge}`))) as AxisRanges
    return [key, rows]
  })) as Record<Key, AxisRanges>)
}

export function positionTaskFromForm(form: FormData): PositionTask {
  return { stages: rangesFromForm(form, v2RangeKeys) }
}

export function goalTaskFromForm(form: FormData): GoalTask {
  return {
    max_episode_steps: formNumber(form, 'max_episode_steps'),
    stage: formNumber(form, 'curriculum-stage'),
    max_stage: formNumber(form, 'curriculum-max-stage'),
    stages: rangesFromForm(form, rangeKeys),
    arrival: readNumbers(form, arrivalKeys, 'arrival'),
    curriculum: readNumbers(form, curriculumKeys, 'curriculum'),
  }
}

function RangeFields({ name, label, values }: { name: string; label: string; values: AxisRanges }) {
  const angular = name.endsWith('initial_rpy_offset_range_rad')
  return <fieldset className="goal-range-fields">
    <legend>{tr(label)}</legend>
    <div className="goal-ranges-grid">{axes.map((axis, index) => {
      const heading = angular ? ['Roll', 'Pitch', 'Yaw'][index] : axis
      return <div key={axis} className="goal-axis-range" role="group" aria-label={tr(heading)}>
        <span>{tr(heading)}</span>
        <input type="number" aria-label={tr(`${heading} 下限`)} name={`${name}-${axis}-min`} step="any" defaultValue={values[index][0]} required />
        <input type="number" aria-label={tr(`${heading} 上限`)} name={`${name}-${axis}-max`} step="any" defaultValue={values[index][1]} required />
      </div>
    })}</div>
  </fieldset>
}

export function EpisodeLengthField({ value }: { value: number }) {
  return <label>{t("单回合最大步数（max_episode_steps）")}
    <input type="number" name="max_episode_steps" min={1} max={100000} step={1} defaultValue={value} required />
  </label>
}

export function PositionRangeFields({ stages, unified = false }: { stages: PositionTask['stages']; unified?: boolean }) {
  return <details className="training-advanced goal-options">
    <summary>{t("目标位置与初始状态范围")}</summary>
    {stages.map((values, index) => <details className="training-advanced goal-stage" key={index}>
      <summary>{t("阶段")} {unified ? 'ABC'[index] : index + 1} · {tr(stageLabels[index])}</summary>
      {(unified ? v2RangeKeys : rangeKeys).map((key) => {
        const range = values[key]
        return range && <RangeFields name={`${index}-${key}`} key={key} label={stageRanges[key]} values={range} />
      })}
    </details>)}
  </details>
}

export function GoalTaskFields({ defaults, wizard }: { defaults: GoalTask; wizard?: boolean }) {
  const [stage, setStage] = useState(defaults.stage)
  const [maxStage, setMaxStage] = useState(defaults.max_stage)
  return <>
    <div data-wizard-step={wizard ? 2 : undefined}><EpisodeLengthField value={defaults.max_episode_steps} />
    <div className="form-columns">
      <label>{t("初始课程阶段")}<select name="curriculum-stage" value={stage} onChange={(event) => {
        const next = Number(event.target.value)
        setStage(next)
        setMaxStage((upper) => Math.max(next, upper))
      }}>
        {stageLabels.map((label, index) => <option key={label} value={index + 1}>{index + 1} · {tr(label)}</option>)}
      </select></label>
      <label>{t("最高课程阶段")}<select name="curriculum-max-stage" value={maxStage} onChange={(event) => setMaxStage(Number(event.target.value))}>
        {stageLabels.map((label, index) => <option key={label} value={index + 1} disabled={index + 1 < stage}>{index + 1} · {tr(label)}</option>)}
      </select></label>
    </div>
    <PositionRangeFields stages={defaults.stages} /></div>
    <details className="training-advanced goal-options" data-wizard-step={wizard ? 3 : undefined}>
      <summary>{t("到达判定与课程推进")}</summary>
      <fieldset>
        <legend>{t("目标到达与持续悬停")}</legend>
        <div className="form-columns">{arrivalKeys.map((key) => <label key={key}>{arrivalFields[key]}
          <input type="number" name={`arrival-${key}`} min={0} step="any" defaultValue={defaults.arrival[key]} required />
        </label>)}</div>
      </fieldset>
      <fieldset>
        <legend>{t("课程推进条件")}</legend>
        <div className="form-columns">
          <label>{curriculumFields.success_threshold}<input type="number" name="curriculum-success_threshold" min={0.01} max={1} step="any" defaultValue={defaults.curriculum.success_threshold} required /></label>
          <label>{curriculumFields.window_episodes}<input type="number" name="curriculum-window_episodes" min={1} max={10000} step={1} defaultValue={defaults.curriculum.window_episodes} required /></label>
        </div>
      </fieldset>
    </details>
  </>
}
