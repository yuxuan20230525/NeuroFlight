import type { Point } from './MetricChart.tsx'
import type { EpisodeScoring } from './trainingScoring.ts'
import type { GateName, TrackingResults } from './trajectory.ts'
import type { CurriculumProgress, EpisodeSample } from './trainingTaskV2.ts'

type EpisodeResult = EpisodeScoring & TrackingResults & {
  builtin_return?: number
  custom_metrics?: Record<string, number>
  task_kind?: EpisodeSample['task_kind']
  yaw_mode?: EpisodeSample['yaw_mode']
  action_saturation_rate?: number | null
  speed_level?: number
  course_stage?: EpisodeSample['course_stage']
  start_step?: number
  space_gates?: number
  passed_space_gates?: number
  step: number
  return?: number | null
  length?: number
  position_rmse_m?: number | null
  arrival_time_s?: number | null
  steady_state_error_m?: number | null
  task_success?: boolean
  tracking_p95_m?: number | null
  tracking_yaw_rmse_rad?: number | null
  tracking_rmse_m?: number | null
  tracking_peak_m?: number | null
  tracking_speed_rmse_m_s?: number | null
  tracking_along_rmse_m?: number | null
  tracking_lateral_rmse_m?: number | null
  tracking_height_rmse_m?: number | null
  route_completed?: boolean
  tracking_precision_success?: boolean
  hover_success?: boolean
  angular_speed_success?: boolean
  position_success?: boolean
  linear_speed_success?: boolean
  tilt_success?: boolean
  position_precision_success?: boolean
  yaw_success?: boolean
  yaw_precision_success?: boolean
  curriculum_stage?: number
  target_position_m?: [number, number, number]
}

export type TrainingProgress = {
  type: string
  step: number
  attempt_id: number | string
  episode_return?: number | null
  position_rmse_m?: number | null
  episodes?: EpisodeResult[]
  curriculum_stage?: number
  curriculum_state?: { stage: number }
  curriculum_progress?: CurriculumProgress | null
}

export type ResourceSample = {
  attempt_id: number | string
  measured_at: number
  cpu_percent: number | null
  rss_bytes: number | null
}

export type Episode = EpisodeResult & { segment: string }

export const rateWindow = 20

export const episodeCharts = {
  path95: { label: '途中位置误差 P95', unit: 'm' },
  motionYaw: { label: '途中航向 RMSE', unit: '°' },
  motionYawPeak: { label: '途中航向峰值', unit: '°' },
  waypointPeak: { label: '航点最大误差', unit: 'm' },
  tracking: { label: '途中位置 RMSE', unit: 'm' },
  tracking_peak: { label: '途中峰值误差', unit: 'm' },
  along: { label: '途中沿程 RMSE', unit: 'm' },
  lateral: { label: '途中横向 RMSE', unit: 'm' },
  height: { label: '途中高度 RMSE', unit: 'm' },
  tracking_speed: { label: '速度跟踪 RMSE', unit: 'm/s' },
  route: { label: `航线完成率（近 ${rateWindow} 回合）`, unit: '%' },
  tracking_position: { label: `途中位置精度通过率（近 ${rateWindow} 回合）`, unit: '%' },
  tracking_yaw: { label: `途中航向精度通过率（近 ${rateWindow} 回合）`, unit: '%' },
  tracking_pass: { label: `途中六项通过率（近 ${rateWindow} 回合）`, unit: '%' },
  terminal: { label: `终点悬停成功率（近 ${rateWindow} 回合）`, unit: '%' },
  returns: { label: '回合回报', unit: '' },
  length: { label: '回合长度', unit: '步' },
  position: { label: '位置 RMSE', unit: 'm' },
  success: { label: `任务成功率（近 ${rateWindow} 回合）`, unit: '%' },
  precision: { label: `末段位置精度通过率（近 ${rateWindow} 回合）`, unit: '%' },
  fixed: { label: '固定航向成功率（近 20 个同模式回合）', unit: '%' },
  tangent: { label: '切向航向成功率（近 20 个同模式回合）', unit: '%' },
  independent: { label: '独立航向成功率（近 20 个同模式回合）', unit: '%' },
  saturation: { label: '动作饱和率', unit: '%' },
  angular: { label: `角速度连续达标率（近 ${rateWindow} 回合）`, unit: '%' },
  linear_hold: { label: `线速度连续达标率（近 ${rateWindow} 回合）`, unit: '%' },
  tilt_hold: { label: `倾角连续达标率（近 ${rateWindow} 回合）`, unit: '%' },
  position_hold: { label: `位置连续达标率（近 ${rateWindow} 回合）`, unit: '%' },
  yaw_success: { label: `航向连续达标率（近 ${rateWindow} 回合）`, unit: '%' },
  yaw_precision: { label: `末段航向精度通过率（近 ${rateWindow} 回合）`, unit: '%' },
  arrival: { label: '到达用时', unit: 's' },
  stable_arrival: { label: '首次稳定到达用时（确认时刻）', unit: 's' },
  tail_hover: { label: '末段连续保持时长', unit: 's' },
  early_bonus: { label: '实际早到分', unit: '分' },
  hover_bonus: { label: '实际持续悬停分', unit: '分' },
  steady: { label: '稳态位置误差', unit: 'm' },
} as const

export const resourceCharts = {
  cpu: { label: 'CPU 使用率', unit: '%' },
  rss: { label: '常驻内存', unit: 'MiB' },
  disk: { label: '检查点累计空间', unit: 'MiB' },
  speed: { label: '检查点间训练速度', unit: '步/秒' },
} as const

type EpisodeChart = keyof typeof episodeCharts
export type ChartKey = EpisodeChart | keyof typeof resourceCharts

export function episodeHistory(progress: TrainingProgress[]): Episode[] {
  return progress.flatMap((point) => {
    if (point.type !== 'progress') return []
    const segment = String(point.attempt_id)
    if (point.episodes?.length) return point.episodes.map((episode) => ({ ...episode, segment }))
    // Older progress records have only one aggregate value per training update.
    if (point.episode_return == null && point.position_rmse_m == null) return []
    return [{ step: point.step, return: point.episode_return, position_rmse_m: point.position_rmse_m, segment }]
  })
}

export function episodeChartWindow(series: Point[], progress: TrainingProgress[], runStart: number) {
  if (series.length === 0) return undefined
  const startsAtRunOrigin = progress.find((point) => point.type === 'progress')?.step === runStart
  let first = startsAtRunOrigin ? runStart : series[0].x
  let last = series[0].x
  for (const { x } of series) {
    first = Math.min(first, x)
    last = Math.max(last, x)
  }
  return { domain: [first, last] as [number, number], recent: !startsAtRunOrigin }
}

// Keep the simulator's frozen decisions, including its timed waypoint checks.
export function movingEpisodes(review: {
  episodes: number
  task_groups?: Record<string, { episodes: number }>
}) {
  const groups = review.task_groups
  if (!groups) return review.episodes
  return ['transfer', 'track', 'race'].reduce((n, name) => n + (groups[name]?.episodes ?? 0), 0)
}

export function trackingPrecision(gates: TrackingResults['tracking_gate_results']) {
  function passed(...names: GateName[]) {
    if (gates === null) return false // The movement segment ended prematurely.
    if (!gates || names.some(name => typeof gates[name] !== 'boolean')) return undefined
    return names.every(name => gates[name])
  }
  return {
    tracking_position: passed('rmse_m', 'p95_m', 'peak_m', 'waypoint_m'),
    tracking_yaw: passed('yaw_rmse_deg', 'yaw_peak_deg'),
  }
}

// Long episodes can outlast the progress query's row limit. Only backfill
// earlier completed episodes from the same attempt, never a later live sample.
export function withEarlierEpisodes(episodes: Episode[], samples: EpisodeSample[], attempt: number | string | null, step: number): Episode[] {
  const segment = String(attempt)
  const first = episodes.find(e => e.segment === segment)?.step ?? step + 1
  const earlier = samples.flatMap(({ attempt_id, completed, metrics }) =>
    completed && String(attempt_id) === segment && metrics?.step != null && metrics.step < first && metrics.step <= step
      ? [{ ...metrics, step: metrics.step, segment }] : []).reverse()
  return [...episodes.filter(e => e.segment !== segment), ...earlier, ...episodes.filter(e => e.segment === segment)]
}

const rateField = {
  tracking_position: 'tracking_position', tracking_yaw: 'tracking_yaw',
  route: 'route_completed', tracking_pass: 'tracking_precision_success', terminal: 'hover_success',
  success: 'task_success',
  angular: 'angular_speed_success',
  linear_hold: 'linear_speed_success',
  tilt_hold: 'tilt_success',
  position_hold: 'position_success',
  precision: 'position_precision_success',
  yaw_success: 'yaw_success',
  yaw_precision: 'yaw_precision_success',
} as const

function rateSeries(episodes: Episode[], field: typeof rateField[keyof typeof rateField]): Point[] {
  let segment: string | undefined
  let lastResults: (boolean | undefined)[] = []

  return episodes.flatMap((episode) => {
    if (episode.segment !== segment) {
      lastResults = []
      segment = episode.segment
    }
    if (!Number.isFinite(episode.step)) return []
    const success = field === 'tracking_position' || field === 'tracking_yaw'
      ? trackingPrecision(episode.tracking_gate_results)[field] : episode[field]
    lastResults.push(success)
    if (lastResults.length > rateWindow) lastResults.shift()
    if (typeof success !== 'boolean') return []
    const recorded = lastResults.filter(value => typeof value === 'boolean')
    return [{ x: episode.step, y: 100 * recorded.filter(Boolean).length / recorded.length, segment }]
  })
}

export function recentTrackingRates(episodes: Episode[], attempt: string | number | null, strict: boolean) {
  const recent = episodes.filter(e => e.segment === String(attempt)).slice(-rateWindow)
  // A final stationary episode can evict an older result without producing a chart point.
  const rate = (key: 'tracking_position' | 'tracking_yaw' | 'tracking_pass') => {
    const values = recent.map(e => key === 'tracking_pass' ? e.tracking_precision_success
      : trackingPrecision(e.tracking_gate_results)[key]).filter(value => typeof value === 'boolean')
    return values.length ? 100 * values.filter(Boolean).length / values.length : undefined
  }
  return {
    position: rate(strict ? 'tracking_position' : 'tracking_pass'),
    yaw: strict ? rate('tracking_yaw') : undefined,
  }
}

const metricField = {
  saturation: 'action_saturation_rate',
  along: 'tracking_along_rmse_m', lateral: 'tracking_lateral_rmse_m', height: 'tracking_height_rmse_m',
  path95: 'tracking_p95_m', motionYaw: 'tracking_yaw_rmse_rad',
  motionYawPeak: 'tracking_yaw_peak_rad', waypointPeak: 'tracking_waypoint_peak_m',
  tracking: 'tracking_rmse_m', tracking_peak: 'tracking_peak_m', tracking_speed: 'tracking_speed_rmse_m_s',
  returns: 'return',
  length: 'length',
  position: 'position_rmse_m',
  arrival: 'arrival_time_s',
  stable_arrival: 'stable_confirmation_s',
  tail_hover: 'tail_stable_s',
  early_bonus: 'early_arrival_bonus',
  hover_bonus: 'sustained_hover_bonus',
  steady: 'steady_state_error_m',
} as const

function isRateChart(chart: ChartKey): chart is keyof typeof rateField {
  return Object.hasOwn(rateField, chart)
}

export function chartSeries(chart: ChartKey, episodes: Episode[], resources: ResourceSample[] = []): Point[] {
  if (chart === 'fixed' || chart === 'tangent' || chart === 'independent') {
    return rateSeries(episodes.filter(episode =>
      (episode.task_kind === 'track' || episode.task_kind === 'race') && episode.yaw_mode === chart), 'task_success')
  }
  if (chart === 'disk' || chart === 'speed') return []
  if (isRateChart(chart)) return rateSeries(episodes, rateField[chart])
  if (chart === 'cpu' || chart === 'rss') {
    const first = resources[0]?.measured_at
    if (first === undefined || !Number.isFinite(first)) return []
    return resources.flatMap((sample) => {
      const raw = chart === 'cpu' ? sample.cpu_percent : sample.rss_bytes
      return raw == null || !Number.isFinite(raw) || !Number.isFinite(sample.measured_at) ? [] : [{
        x: sample.measured_at - first, y: chart === 'cpu' ? raw : raw / 2 ** 20, segment: String(sample.attempt_id),
      }]
    })
  }
  return episodes.flatMap((episode) => {
    const raw = episode[metricField[chart]]
    return raw == null || !Number.isFinite(raw) || !Number.isFinite(episode.step) ? [] : [{
      x: episode.step, y: chart==='motionYaw' || chart==='motionYawPeak' ? raw*180/Math.PI : chart === 'saturation' ? raw*100 : raw, segment: episode.segment,
    }]
  })
}
