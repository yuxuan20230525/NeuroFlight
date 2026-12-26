export const scoringFields = {
  position_weight: '逐步位置误差权重',
  early_arrival_max: '早到分权重（最高分）',
  sustained_hover_max: '持续悬停分权重（最高分）',
} as const

export const scoringKeys = Object.keys(scoringFields) as (keyof typeof scoringFields)[]
export type ScoringWeights = Record<keyof typeof scoringFields, number>

const limitKeys = [
  'base_step_max', 'base_episode_max', 'early_arrival_max', 'sustained_hover_max',
  'yaw_penalty_max_per_step', 'episode_return_upper_bound',
] as const

const positionExampleKeys = [
  'position_error_m', 'position_cost', 'base_step_reward', 'loss_from_full_score',
] as const

export type RewardSummary = {
  version: string
  max_episode_steps: number
  control_dt_s: number
  control_hz: number
  nominal_duration_s: number
  weights: Record<string, number>
  formulas: Record<string, string>
  limits: Record<typeof limitKeys[number], number> & { attainability: string; tracking_joint_max?: number; tracking_waypoint_max?: number; tracking_position_mse_cap?: number; tracking_yaw_mse_cap?: number }
  precision_at_limit?: TermValues
  position_error_example?: Record<typeof positionExampleKeys[number], number>
}

export type EpisodeScoring = {
  base_return?: number
  early_arrival_bonus?: number
  sustained_hover_bonus?: number
  first_stable_start_s?: number | null
  stable_confirmation_s?: number | null
  tail_stable_s?: number
  interrupted_stable_s?: number
  longest_interrupted_stable_s?: number
  reward_components?: Record<string, number>
  confirmed_segments_s?: number
  reward_costs?: Record<string, number>
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown> : {}
}

export function isScoringWeight(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1_000_000
}

export function hasScoringWeights(value: unknown): value is ScoringWeights {
  const weights = record(value)
  return scoringKeys.every((key) => isScoringWeight(weights[key]))
}

export function rewardSummaryFrom(value: unknown): RewardSummary | null {
  const summary = record(value)
  const limits = record(summary.limits)
  const weights = record(summary.weights)
  const formulas = record(summary.formulas)
  const timing = ['max_episode_steps', 'control_dt_s', 'control_hz', 'nominal_duration_s']
  if (typeof summary.version !== 'string' || typeof limits.attainability !== 'string' ||
    !timing.every((key) => Number.isFinite(summary[key])) || !limitKeys.every((key) => Number.isFinite(limits[key])) ||
    !hasScoringWeights(weights) || Object.values(weights).some((weight) => !Number.isFinite(weight)) ||
    typeof formulas.base_step !== 'string' || Object.values(formulas).some((formula) => typeof formula !== 'string')) {
    return null
  }
  if (summary.precision_at_limit !== undefined &&
    !precisionKeys.every(key => isScoringWeight(record(summary.precision_at_limit)[key]))) return null
  if (summary.position_error_example !== undefined) {
    const example = record(summary.position_error_example)
    if (!positionExampleKeys.every((key) => typeof example[key] === 'number' &&
      Number.isFinite(example[key]) && example[key] >= 0) ||
      Number(example.base_step_reward) > 1 || Number(example.loss_from_full_score) > 1) return null
  }
  return summary as RewardSummary
}

export function scoreValue(value: number | null | undefined, unit: string): string {
  return value == null || !Number.isFinite(value)
    ? '无记录' : `${value.toLocaleString('zh-CN', { maximumSignificantDigits: 12 })}${unit ? ` ${unit}` : ''}`
}

export function parsePositionErrorExample(value: string): number | null {
  const input = value.trim()
  if (!/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(input)) return null
  const error = Number(input)
  return Number.isFinite(error) ? error : null
}

export function stableTimeLabel(value: number | null | undefined): string {
  return value === null ? '未达到' : scoreValue(value, 's')
}

export const precisionThresholdLabel = '达标阈值'
export const precisionTerms = {
  position: { label: '位置', limit: 'position_m', gate: 'position' },
  linear_velocity: { label: '线速度', limit: 'linear_speed_m_s', gate: 'linear_speed' },
  tilt: { label: '倾角', limit: 'tilt_deg', gate: 'tilt' },
  yaw: { label: '航向', limit: 'yaw_error_deg', gate: 'yaw' },
  angular_velocity: { label: '角速度', limit: 'angular_speed_rad_s', gate: 'angular_speed' },
} as const
export type PrecisionKey = keyof typeof precisionTerms
export const precisionKeys = Object.keys(precisionTerms) as PrecisionKey[]
export type TermValues = Record<PrecisionKey, number>
export const precisionFields = { cost_caps: '代价上限', half_cost_multiples: '灵敏度倍数' } as const
export type PrecisionField = keyof typeof precisionFields
export const precisionFieldKeys = Object.keys(precisionFields) as PrecisionField[]

export function recentRewards(episodes: (EpisodeScoring & { return?: number | null })[]) {
  const rows = episodes.slice(-100)
  if (!rows.length || rows.some(row => !Number.isFinite(row.return) ||
    !precisionKeys.every(key => Number.isFinite(row.reward_components?.['precision_' + key])) ||
    !Number.isFinite(row.early_arrival_bonus) || !Number.isFinite(row.sustained_hover_bonus))) return null
  const mean = (get: (row: typeof rows[number]) => number) =>
    rows.reduce((sum, row) => sum + get(row), 0) / rows.length
  const terms = Object.fromEntries(precisionKeys.map(key =>
    [key, mean(row => row.reward_components!['precision_' + key])])) as TermValues
  return {
    count: rows.length, terms, total: Object.values(terms).reduce((sum, value) => sum + value, 0),
    reward: mean(row => row.return!), early: mean(row => row.early_arrival_bonus!), hover: mean(row => row.sustained_hover_bonus!),
  }
}

export type RecentRewards = ReturnType<typeof recentRewards>
