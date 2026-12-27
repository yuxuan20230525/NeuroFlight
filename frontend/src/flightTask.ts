import type { CourseStage, UnifiedCurriculum, SuccessV2 } from './trainingTaskV2.ts'

export const missionNames = {
  hover: '悬停与恢复', yaw: '大角度转向', transfer: '位置转移', track: '三维跟踪', race: '高速穿越',
}
export type Mission = keyof typeof missionNames

export function transferFacts(source: Record<string, unknown>): [string, string][] {
  const { phase, arm, source_run, checkpoint_id, pilot_run, pilot_checkpoint_id, actor_sha256 } = source
  if (source.version !== 'unified-transfer-v1' || (arm !== 'A' && arm !== 'B' && arm !== 'C')) return []
  const title = { A: '直接迁移', B: '离线蒸馏', C: '随机初始化' }[arm]
  const rows: [string, string][] = [
    ['Actor 初始化', (phase === 'formal' ? '正式训练' : '短训') + ' · ' + arm + ' · ' + title],
  ]
  if (phase === 'formal') rows.push(['实际载入的短训检查点', pilot_run + ' / ' + pilot_checkpoint_id])
  if (arm !== 'C') rows.push([arm === 'B' ? '离线教师' : '原始策略来源', source_run + ' / ' + checkpoint_id])
  rows.push(['起始 Actor SHA-256', String(actor_sha256)])
  return rows
}

export function referenceTransferFacts(source: Record<string, unknown>): [string, string][] {
  const { source_run, checkpoint_id, source_step, source_model_sha256 } = source
  if (typeof source_run !== 'string' || typeof checkpoint_id !== 'string') return []
  return [
    ['Actor 初始化', '最佳悬停 Actor · 19 → 30 维'],
    ['原始策略来源', source_run + ' / ' + checkpoint_id],
    ...(typeof source_step === 'number' ? [
      ['来源检查点步数', source_step.toLocaleString('zh-CN') + ' 步'],
    ] satisfies [string, string][] : []),
    ...(typeof source_model_sha256 === 'string' ? [
      ['来源模型 SHA-256', source_model_sha256],
    ] satisfies [string, string][] : []),
  ]
}
export const flightWeights: Record<string, string> = {
  along: '沿线', lateral: '横向', height: '高度', velocity: '速度残差', yaw: '航向',
  rate: '角速度残差', tilt: '倾角', smooth: '动作变化', saturation: '动作饱和',
  waypoint: '定时航点', pace: '有效速度加分上限',
}
export type FlightSettings = {
  version: string
  mix_percent: Record<CourseStage, Record<Mission, number>>
  speeds_m_s: Record<CourseStage, number[]>
  yaw_practice_deg: Record<CourseStage, number>
  weights: Record<string, number>
  race_multiplier: number
  pause_probability: number
  pause_s: number
  endpoint_s: number
  gate_radius_m: number
  task_min_samples: number
  task_success_floor: number
  mode_min_fraction: number
  mode_success_floor: number
}
export type FlightDraft = {
  unified: FlightSettings
  max_episode_steps: number
  success: SuccessV2
  curriculum: UnifiedCurriculum
  scoring: { early_arrival_max: number; sustained_hover_max: number }
}
export type FlightPreview = {
  timing?: { version: string; yaw_acceleration_rad_s2: number; yaw_jerk_rad_s3: number }
  draft: FlightDraft
  example_error_m: number
  example: Record<string, {score: number; deduction: number}>
  summary: { version: string; control_hz: number; formulas: Record<string, string>
    limits: { episode_return_upper_bound: number; attainability: string } }
  reference_observation?: ReferenceObservation
}

export type ReferenceObservation = {
  unavailable_reason?: string | null
  version: 'planned-reference-v1'
  dimensions: 30
  lookahead_s: number
  steps: number
  source: { source_run: string; checkpoint_id: string; step: number; source_model_sha256: string }
}

export function referenceTrainingOptions(reference: ReferenceObservation) {
  if (reference.unavailable_reason) throw new Error(reference.unavailable_reason)
  return { reference_observation_version: reference.version }
}

export type UnifiedExpansion = {
  dimensions: number
  changes: { reference_observation_version: string; reference_initialization?: string }
}

export function ppoForkOptions(overrides: Record<string, unknown>, expansion?: UnifiedExpansion) {
  if ('algo' in overrides && overrides.algo !== 'ppo') throw new Error('SAC 训练待完善，当前仅支持派生 PPO。')
  if (!expansion) return overrides
  if ('reference_observation_version' in overrides || 'reference_initialization' in overrides) {
    throw new Error('请选择表单或高级配置中的一种方式调整预判输入。')
  }
  return { ...overrides, ...expansion.changes }
}

export const referenceInputs = '参考三维速度、航向角速度、三维加速度、航向角加速度和前视位置偏移'

// Only modify numeric leaves of the server-supplied draft. Never send preview-only
// fields, derived scores or a legacy velocity-lead / hold-actor configuration.
export function flightFromForm(form: FormData, draft: FlightDraft): FlightDraft {
  function read(value: unknown, path: string): unknown {
    if (Array.isArray(value)) return value.map((v, i) => read(v, path + '.' + i))
    if (value && typeof value === 'object') {
      return Object.fromEntries(Object.entries(value).map(([k,v]) => [k,read(v,path + '.' + k)]))
    }
    if (typeof value !== 'number' || !form.has(path)) return value
    const field = form.get(path)
    if (typeof field !== 'string' || !field.trim() || !Number.isFinite(Number(field))) throw new Error('请填完数值设置。')
    return Number(field)
  }
  return read(draft, 'flight') as FlightDraft
}

export const flightTitle = '统一 Actor · 悬停与长距离高速飞行'
export const referenceFlightTitle = '统一 Actor · 30 维预判控制'

export function unifiedFlightTitle(dimensions?: number) {
  if (dimensions === 26 || dimensions === 27) return '统一 Actor · ' + dimensions + ' 维输入对照'
  return dimensions === 32 ? '统一 Actor · 32 维航向预判控制' : dimensions === 30 ? referenceFlightTitle : flightTitle
}

// During a reset the new sample can arrive before the first progress event of its gear.
export function flightOverview(settings: FlightSettings, stage: CourseStage,
  sample: import('./trainingTaskV2.ts').EpisodeSample | null | undefined,
  progress: import('./trainingTaskV2.ts').CurriculumProgress | null) {
  const window = progress?.stage === stage ? progress : null
  const level = sample?.speed_level ?? window?.speed_level
  const stats = window?.speed_level === level ? window : null
  const limits = settings.speeds_m_s[stage]
  const speed = level == null ? undefined : limits[level]
  const mix = settings.mix_percent[stage]
  const rows = (Object.keys(missionNames) as Mission[]).map(key => {
    const group = stats?.task_groups?.[key]
    const status = !mix[key] ? '未启用' : !group?.episodes ? '暂无样本'
      : group.episodes < settings.task_min_samples ? '样本不足' : group.passed ? '达标' : '未达标'
    return { key, group, status, share: mix[key] }
  })
  return { stats, rows, level, gears: limits.length, speed,
    raceSpeed: speed != null && mix.race ? speed * settings.race_multiplier : undefined }
}
