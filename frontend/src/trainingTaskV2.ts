import type { PositionTask } from './GoalTaskFields.tsx'
import { precisionFieldKeys, precisionKeys, scoringKeys } from './trainingScoring.ts'
import type { EpisodeScoring, ScoringWeights, TermValues } from './trainingScoring.ts'

export const successFields = {
  position_m: { label: '位置误差上限', unit: 'm' },
  linear_speed_m_s: { label: '线速度范数上限', unit: 'm/s' },
  tilt_deg: { label: '机体倾角上限', unit: '°' },
  yaw_error_deg: { label: '航向误差绝对值上限', unit: '°' },
  angular_speed_rad_s: { label: '角速度范数上限', unit: 'rad/s' },
  hold_s: { label: '末段连续保持时长', unit: 's' },
} as const

export const speedFields = {
  max_speed_m_s: '速度范数上限',
  max_horizontal_m_s: '水平速度上限',
  max_vertical_m_s: '垂直速度上限',
} as const

export const successKeys = Object.keys(successFields) as (keyof typeof successFields)[]
export const speedKeys = Object.keys(speedFields) as (keyof typeof speedFields)[]
export const courseStages = ['A', 'B', 'C'] as const
export const yawDegreesPerStage = [30, 90, 180] as const

export type CourseStage = typeof courseStages[number]
export type SuccessV2 = Record<keyof typeof successFields, number>
type StepSchedule = { stage_b_step: number | null; stage_c_step: number | null }
export type SpeedStage = Record<keyof typeof speedFields, number>
export type UnifiedCurriculum = {
  initial_stage: CourseStage
  max_stage: CourseStage
  window_episodes: number
  success_threshold: number
}
export type CurriculumProgress = Pick<UnifiedCurriculum, 'max_stage' | 'window_episodes' | 'success_threshold'> & {
  stage: CourseStage
  success_count: number
  sample_count: number
  speed_level?: number
  trajectory_count?: number
  headings_by_task?: Record<string, import('./trajectory.ts').HeadingStats>
  task_groups?: Record<string, {episodes: number; successes: number; success_rate: number | null; passed: boolean}>
  heading_modes?: import('./trajectory.ts').HeadingStats
  yaw_limit_deg?: number
}

export type Precision = {
  cost_caps: TermValues
  half_cost_multiples: TermValues
  bonus_mode?: 'strict' | 'segments'
  version: string
  yaw_levels_deg: Record<CourseStage, number[]>
  noise: { initial_std: number; near_std: number; max_std: number }
}
export type GoalTaskV2 = {
  unified?: import('./flightTask.ts').FlightSettings
  trajectory?: import('./trajectory.ts').Trajectory
  precision?: Precision
  max_episode_steps: number
  position_task: PositionTask
  success: SuccessV2
  scoring?: ScoringWeights
  yaw_weight: number | null
  curriculum?: UnifiedCurriculum
  yaw_curriculum?: StepSchedule
  speed_curriculum: Partial<StepSchedule> & { stages: SpeedStage[] }
  initial_curriculum_stages?: { speed: CourseStage; yaw: CourseStage }
}

export type EpisodeSample = {
  task_kind?: import('./flightTask.ts').Mission
  speed_level?: number
  speed_limit_m_s?: number
  planned_mean_speed_m_s?: number
  planned_peak_speed_m_s?: number
  planned_peak_yaw_accel_rad_s2?: number
  episode_horizon?: number
  attempt_id?: number | string
  episode_index: number
  start_step: number
  target_position_m?: [number, number, number]
  final_target_position_m?: [number, number, number]
  yaw_mode?: import('./trajectory.ts').YawMode
  route_spec?: import('./trajectory.ts').Leg
  target_yaw_rad?: number
  initial_linear_velocity_world_m_s?: [number, number, number]
  initial_speed_m_s?: number
  speed_stage?: CourseStage
  yaw_stage?: CourseStage
  course_stage?: CourseStage
  yaw_limit_deg?: number
  completed?: boolean
  metrics?: EpisodeScoring & import('./trajectory.ts').TrackingResults & {
    step?: number
    tracking_p95_m?: number | null
    effective_speed_m_s?: number | null
    passed_space_gates?: number
    space_gates?: number
    tracking_yaw_rmse_rad?: number | null
    return?: number | null
    end_reason?: string
    task_success?: boolean
    tracking_rmse_m?: number | null
    tracking_peak_m?: number | null
    tracking_speed_rmse_m_s?: number | null
    route_completed?: boolean
    tracking_precision_success?: boolean
    hover_success?: boolean
    arrival_time_s?: number | null
    position_success?: boolean
    linear_speed_success?: boolean
    angular_speed_success?: boolean
    tilt_success?: boolean
    hold_gate_passes?: number
    yaw_success?: boolean
    position_precision_success?: boolean
    yaw_precision_success?: boolean
  } | null
}

export function isGoalTaskV2(raw: GoalTaskV2 | null | undefined): raw is GoalTaskV2 {
  return Boolean(raw?.success && raw.position_task && (raw.curriculum || raw.yaw_curriculum) && raw.speed_curriculum?.stages?.length === 3)
}

export function isUnifiedGoalTask(raw: GoalTaskV2 | null): raw is GoalTaskV2 & { curriculum: UnifiedCurriculum } {
  const course = raw?.curriculum
  return isGoalTaskV2(raw) && course != null && courseStages.includes(course.initial_stage) &&
    courseStages.includes(course.max_stage) && Number.isInteger(course.window_episodes) && Number.isFinite(course.success_threshold)
}

export function readFormNumber(form: FormData, name: string): number {
  const value = form.get(name)
  return typeof value === 'string' && value.trim() !== '' ? Number(value) : NaN
}

export function successV2FromForm(form: FormData): Pick<GoalTaskV2, 'max_episode_steps' | 'success'> {
  return {
    max_episode_steps: readFormNumber(form, 'max_episode_steps'),
    success: Object.fromEntries(successKeys.map((key) => [key, readFormNumber(form, `success-${key}`)])) as SuccessV2,
  }
}

export function unifiedCurriculumFromForm(form: FormData, defaults: UnifiedCurriculum): UnifiedCurriculum {
  return {
    ...defaults,
    window_episodes: readFormNumber(form, 'unified-window_episodes'),
    success_threshold: readFormNumber(form, 'unified-success_threshold'),
  }
}

export function scoringFromForm(form: FormData): ScoringWeights | undefined {
  if (!scoringKeys.some((key) => form.has(`scoring-${key}`))) return undefined
  return Object.fromEntries(scoringKeys.map((key) => [key, readFormNumber(form, `scoring-${key}`)])) as ScoringWeights
}

export function precisionFromForm(form: FormData, defaults: Precision): Precision {
  const result = { ...defaults }
  for (const field of precisionFieldKeys) {
    for (const key of precisionKeys) {
      const name = field + '-' + key
      if (form.has(name)) result[field] = { ...result[field], [key]: readFormNumber(form, name) }
    }
  }
  const mode = form.get('bonus_mode')
  if (mode === 'segments' || (mode === 'strict' && defaults.bonus_mode)) result.bonus_mode = mode
  return result
}

export function goalTaskV2FromForm(form: FormData, positionTask: PositionTask, curriculum: UnifiedCurriculum, precision?: Precision): GoalTaskV2 {
  const scoring = scoringFromForm(form)
  return {
    ...(scoring ? { scoring } : {}),
    ...(precision && scoring ? { precision: precisionFromForm(form, precision) } : {}),
    ...successV2FromForm(form),
    position_task: positionTask,
    yaw_weight: readFormNumber(form, 'yaw_weight'),
    curriculum: unifiedCurriculumFromForm(form, curriculum),
    speed_curriculum: {
      stages: courseStages.map((_, index) => Object.fromEntries(
        speedKeys.map((key) => [key, readFormNumber(form, `speed-${index}-${key}`)]),
      ) as SpeedStage),
    },
  }
}

export function degrees(rad: number): number {
  return rad * 180 / Math.PI
}
