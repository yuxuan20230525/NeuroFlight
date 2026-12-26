import { readFormNumber } from './trainingTaskV2.ts'

export const shapeNames = { line: '直线 / 折返', circle: '圆形', eight: '八字形' }
export const yawNames = { fixed: '固定航向', tangent: '沿路径转向', independent: '独立航向' }
export type YawMode = keyof typeof yawNames
export type Shape = keyof typeof shapeNames | 'random' | 'weave-v1'
export type Motion = {
  yaw_modes: YawMode[]; hold_anchor: boolean; position_scale_m: number; angular_scale_rad_s: number
  yaw_scale_deg: number; mode_min_fraction: number; mode_success_floor: number
}
export type Leg = {
  shape: Shape; bend?: number; waves?: number; span_m: number; segment_steps: number; repeats: number
  curvature_max_m_inv?: number; turn_span_m?: number; height_amplitude_m?: number; height_wavelength_m?: number
}
export function routeName(shape: Shape) {
  if (shape === 'weave-v1') return '三维随机换向'
  if (shape === 'random') return '历史等高径向曲线'
  return shapeNames[shape]
}

function withHeight(leg: Leg, amplitude: number) {
  if (leg.shape !== 'weave-v1' || !Number.isFinite(amplitude) || amplitude < 0)
    throw new Error('请为三维随机航线填写非负的高度振幅。')
  return { ...leg, height_amplitude_m: amplitude }
}
export type Guidance = {
  version: string; enabled: boolean; forward_s: number; lateral_s: number; max_offset_m: number
}
export const gateLabels = {
  rmse_m:'位置 RMSE', p95_m:'位置 P95', peak_m:'位置峰值', waypoint_m:'定时航点', yaw_rmse_deg:'航向 RMSE', yaw_peak_deg:'航向峰值',
} as const
export const trackingTerms = {
  position_mse:'位置均方扣分', yaw_mse:'航向均方扣分',
  joint:'位置与航向联合加分', waypoint:'航点得分', tail:'位置长尾扣分', position_peak:'位置峰值扣分', yaw_peak:'航向峰值扣分',
} as const
type MseKey = 'position_mse' | 'yaw_mse'
export type TrackingWeights = Record<Exclude<keyof typeof trackingTerms, MseKey>, number> &
  Partial<Record<MseKey, number>>
export type GateName = keyof typeof gateLabels
export const gateNames = Object.keys(gateLabels) as GateName[]
export const trackingKeys = Object.keys(trackingTerms) as (keyof TrackingWeights)[]
export function trackingFields(weights: TrackingWeights) {
  return trackingKeys.filter(key => key in weights)
}
export type HeadingStats = Partial<Record<YawMode, {
  episodes: number; successes: number; success_rate: number | null; passed: boolean
}>>
export type HeadingDeltas = Partial<Record<YawMode, number>>

export function headingDeclines(deltas?: HeadingDeltas) {
  return (Object.keys(yawNames) as YawMode[]).flatMap(mode => {
    const delta = deltas?.[mode]
    return delta != null && delta < 0 ? [yawNames[mode] + '少通过 ' + (-delta) + ' 条'] : []
  })
}

export type TrackingResults = {
  tracking_yaw_peak_rad?: number | null
  tracking_waypoint_peak_m?: number | null
  tracking_gate_results?: Record<GateName,boolean> | null
}
export function gateSummary(v: TrackingResults['tracking_gate_results']) {
  if (!v) return '移动段未完成'
  const missed = gateNames.filter(k=>!v[k])
  return missed.length ? '未通过 · '+missed.map(k=>gateLabels[k]).join('、') : '六项全部通过'
}
export type Trajectory = {
  p95_m?: number
  yaw_rmse_deg?: number
  yaw_peak_deg?: number
  tracking_rewards?: TrackingWeights
  motion?: Motion
  guidance?: Guidance
  version: string
  variant: 'position' | 'velocity'
  circle_placement?: 'centered' | 'nearest'
  settle_steps: number
  rmse_m: number
  peak_m: number
  waypoint_m: number
  velocity_weight: number
  stages: Leg[]
}
export type RouteDefaults = { trajectory: Trajectory; max_episode_steps: number; shapes: Shape[] }

export function trajectoryFromForm(form: FormData, defaults: Trajectory): Trajectory {
  if (defaults.motion) {
    const stages = defaults.stages.map((leg,i) => leg.shape === 'weave-v1'
      ? withHeight(leg, readFormNumber(form, 'route-height-' + i)) : leg)
    const result = { ...defaults, stages, rmse_m: readFormNumber(form,'route-rmse_m'),
      peak_m: readFormNumber(form,'route-peak_m'), waypoint_m: readFormNumber(form,'route-waypoint_m'),
      motion: { ...defaults.motion, position_scale_m: readFormNumber(form,'route-position_scale_m'),
        angular_scale_rad_s: readFormNumber(form,'route-angular_scale_rad_s'),
        yaw_scale_deg: readFormNumber(form,'route-yaw_scale_deg') } }
    if (defaults.tracking_rewards) {
      for (const key of gateNames) {
        const value = readFormNumber(form,'route-'+key)
        if (!Number.isFinite(value) || value <= 0) throw new Error(gateLabels[key]+' 须为正数。')
        result[key] = value
      }
      if (result.p95_m! > result.peak_m) throw new Error('位置 P95 门槛不能高于位置峰值。')
      if (result.yaw_peak_deg! > 180 || result.yaw_rmse_deg! > result.yaw_peak_deg!)
        throw new Error('航向 RMSE 不能高于航向峰值，峰值不超过 180°。')
      result.motion.position_scale_m = result.rmse_m
      result.motion.yaw_scale_deg = result.yaw_rmse_deg!
      result.tracking_rewards = {...defaults.tracking_rewards}
      for (const key of trackingFields(defaults.tracking_rewards)) {
        const value = readFormNumber(form,'tracking-'+key)
        if (!Number.isFinite(value) || value < 0 || value > 1) throw new Error(trackingTerms[key]+' 请填写 0 至 1。')
        result.tracking_rewards[key] = value
      }
    }
    if (result.peak_m < result.rmse_m) throw new Error('途中峰值门槛不能低于 RMSE 门槛。')
    return result
  }
  const variant = form.get('route-mode')
  if (variant !== 'position' && variant !== 'velocity') throw new Error('请选择轨迹观测方式。')
  const number = (key: string) => readFormNumber(form, 'route-' + key)
  const placement = form.get('route-placement') ?? defaults.circle_placement
  if (placement != null && placement !== 'centered' && placement !== 'nearest') throw new Error('请选择圆形航线放置方式。')
  const guidance = defaults.guidance && (form.has('route-compensate') ? {
    ...defaults.guidance,
    enabled: true,
    forward_s: number('forward_s'), lateral_s: number('lateral_s'), max_offset_m: number('max_offset_m'),
  } : { ...defaults.guidance, enabled: false })
  if (guidance && ![guidance.forward_s, guidance.lateral_s, guidance.max_offset_m].every(Number.isFinite))
    throw new Error('请填写完整的速度补偿参数。')
  const config: Trajectory = {
    ...(guidance ? { guidance } : {}),
    ...(placement ? {circle_placement: placement} : {}),
    version: defaults.version, variant, settle_steps: number('settle_steps'),
    rmse_m: number('rmse_m'), peak_m: number('peak_m'), waypoint_m: number('waypoint_m'),
    velocity_weight: variant === 'velocity' ? number('velocity_weight') : defaults.velocity_weight,
    stages: defaults.stages.map((_, i) => ({
      shape: form.get('route-shape-' + i) as Shape,
      span_m: number('span-' + i), segment_steps: number('steps-' + i), repeats: number('repeat-' + i),
    })),
  }
  if (config.peak_m < config.rmse_m) throw new Error('途中峰值门槛不能低于 RMSE 门槛。')
  return config
}

// Motion stages must share one time budget. Keep preparation and terminal dwell unchanged.
export function previewRoute(trajectory: Trajectory, horizon: number, index: number,
                             shape: Shape, segmentSteps: number, height?: number) {
  const current = trajectory.stages[index]
  if (!current || !Number.isSafeInteger(segmentSteps) || segmentSteps < 4)
    throw new Error('每段步数须为至少 4 的整数。')
  if (trajectory.motion) {
    if (shape !== current.shape || (shape !== 'weave-v1' && shape !== 'random'))
      throw new Error('随机轨迹不能切换到固定模板。')
    const duration = current.repeats * segmentSteps
    const stages = trajectory.stages.map((leg,i) => {
      const steps = duration / leg.repeats
      if (!Number.isSafeInteger(steps) || steps < 10) throw new Error('请填写能让三个阶段移动时长一致的每段步数。')
      const updated = i === index && height !== undefined ? withHeight(leg,height) : leg
      return { ...updated, segment_steps: steps }
    })
    return { trajectory: { ...trajectory, stages },
      max_episode_steps: horizon + duration - current.repeats * current.segment_steps }
  }
  if (!(shape in shapeNames)) throw new Error('请选择与当前策略兼容的预览航线。')
  const stages = trajectory.stages.map((leg, i) =>
    i === index ? { ...leg, shape, segment_steps: segmentSteps } : leg)
  return {
    trajectory: { ...trajectory, stages },
    max_episode_steps: horizon + current.repeats * (segmentSteps - current.segment_steps),
  }
}
