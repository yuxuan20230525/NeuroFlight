export type Vec3 = [number, number, number]
export type Vec4 = [number, number, number, number]

type GatePlane = { center_m: Vec3; normal: Vec3 }

export type PolicyFrame = {
  result?: Partial<Record<'tracking_p95_m' | 'tracking_peak_m' | 'tracking_yaw_rmse_rad' | 'tracking_yaw_peak_rad' |
    'tracking_waypoint_peak_m' | 'effective_speed_m_s' | 'first_peak_breach_step', number>>
  tracking?: { phase: 'settle' | 'track' | 'hold'; velocity_m_s: Vec3; rmse_m: number | null
    passed: number; total: number; guide_m: Vec3[]
    horizon?: number; speed_cap_m_s?: number; yaw_mode?: import('./trajectory.ts').YawMode
    crossed_gates?: number; space_gates?: number; gate_planes?: GatePlane[]; gate_radius_m?: number
    guidance_position_m?: Vec3; guidance_limited?: boolean }
  episode: number
  seed: number
  decision_step: number
  target_position_m: Vec3
  target_yaw_rad: number
  position_error_m: number
  yaw_error_rad: number
  hold_s: number
  task_success: boolean | null
  end_reason: string | null
}

export type Snapshot = {
  policy?: PolicyFrame
  schema_version: 1
  session_id: string
  sequence: number
  tick: number
  sim_time_s: number
  profile: string
  position_world: Vec3
  orientation_xyzw: Vec4
  linear_velocity_world: Vec3
  angular_velocity_body: Vec3
  rotor_speeds_rad_s: Vec4
  ground_contact: boolean
  rotor_max_speeds_rad_s?: Vec4
  rotor_positions_body_m?: [Vec3, Vec3, Vec3, Vec3]
  collision_template?: 'x500' | 'generic'
  center_of_mass_body_m?: Vec3
  rotor_spin_directions?: ['cw' | 'ccw', 'cw' | 'ccw', 'cw' | 'ccw', 'cw' | 'ccw']
}

export type StreamStatus = 'connecting' | 'live' | 'stale' | 'offline'

export const STALE_AFTER_MS = 1200

function number(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function counter(value: unknown): value is number {
  return number(value) && Number.isSafeInteger(value) && value >= 0
}

function vector(value: unknown, length: 3): value is Vec3
function vector(value: unknown, length: 4): value is Vec4
function vector(value: unknown, length: number): value is number[] {
  return Array.isArray(value) && value.length === length && value.every(number)
}

function gatePlane(value: unknown): value is GatePlane {
  if (!value || typeof value !== 'object') return false
  const plane = value as Record<string, unknown>
  return vector(plane.center_m, 3) && vector(plane.normal, 3) && Math.abs(Math.hypot(...plane.normal) - 1) < 1e-3
}

export function decodeSnapshot(raw: unknown): Snapshot | null {
  if (typeof raw !== 'string') return null
  let data: unknown
  try {
    data = JSON.parse(raw)
  } catch {
    return null
  }
  if (typeof data !== 'object' || data === null) return null

  const sample = data as Record<string, unknown>
  if (
    sample.schema_version !== 1 ||
    typeof sample.session_id !== 'string' || !sample.session_id ||
    !counter(sample.sequence) || !counter(sample.tick) ||
    !number(sample.sim_time_s) || sample.sim_time_s < 0 ||
    typeof sample.profile !== 'string' || !sample.profile ||
    !vector(sample.position_world, 3) || !vector(sample.orientation_xyzw, 4) ||
    Math.abs(Math.hypot(...sample.orientation_xyzw) - 1) > 1e-3 ||
    !vector(sample.linear_velocity_world, 3) || !vector(sample.angular_velocity_body, 3) ||
    !vector(sample.rotor_speeds_rad_s, 4) || sample.rotor_speeds_rad_s.some((speed) => speed < 0) ||
    typeof sample.ground_contact !== 'boolean' ||
    (sample.rotor_max_speeds_rad_s !== undefined && (!vector(sample.rotor_max_speeds_rad_s, 4) || sample.rotor_max_speeds_rad_s.some((speed) => speed <= 0))) ||
    (sample.rotor_positions_body_m !== undefined && (!Array.isArray(sample.rotor_positions_body_m) ||
      sample.rotor_positions_body_m.length !== 4 || !sample.rotor_positions_body_m.every((position) => vector(position, 3)))) ||
    (sample.collision_template !== undefined && sample.collision_template !== 'x500' && sample.collision_template !== 'generic') ||
    (sample.center_of_mass_body_m !== undefined && !vector(sample.center_of_mass_body_m, 3)) ||
    (sample.rotor_spin_directions !== undefined && (!Array.isArray(sample.rotor_spin_directions) ||
      sample.rotor_spin_directions.length !== 4 || !sample.rotor_spin_directions.every((spin) => spin === 'cw' || spin === 'ccw')))
  ) return null

  if (sample.policy !== undefined) {
    const p = sample.policy as Record<string, unknown>
    if (!p || !counter(p.episode) || !counter(p.decision_step) || !counter(p.seed) ||
      !vector(p.target_position_m, 3) || !number(p.target_yaw_rad) || !number(p.yaw_error_rad) ||
      !number(p.position_error_m) || p.position_error_m < 0 || !number(p.hold_s) || p.hold_s < 0 ||
      (p.task_success !== null && typeof p.task_success !== 'boolean') ||
      (p.end_reason !== null && typeof p.end_reason !== 'string')) return null
    if (p.result !== undefined && (p.task_success === null || !p.result || typeof p.result !== 'object' ||
      Array.isArray(p.result) || !Object.values(p.result).every(v => number(v) && v >= 0))) return null
    if (p.tracking !== undefined) {
      const t = p.tracking as Record<string, unknown>
      if (!t || typeof t.phase !== 'string' || !['settle','track','hold'].includes(t.phase) || !vector(t.velocity_m_s,3) ||
        ((t.guidance_position_m !== undefined || t.guidance_limited !== undefined) &&
          (!vector(t.guidance_position_m, 3) || typeof t.guidance_limited !== 'boolean')) ||
        (t.horizon !== undefined && (!counter(t.horizon) || t.horizon < 1 || t.horizon < p.decision_step ||
          !number(t.speed_cap_m_s) || t.speed_cap_m_s <= 0 || !['fixed','tangent','independent'].includes(String(t.yaw_mode)) ||
          !counter(t.crossed_gates) || !counter(t.space_gates) || t.crossed_gates > t.space_gates)) ||
        ((t.gate_planes !== undefined || t.gate_radius_m !== undefined) &&
          (!counter(t.space_gates) || !counter(t.crossed_gates) || t.crossed_gates > t.space_gates ||
          !number(t.gate_radius_m) || t.gate_radius_m <= 0 || !Array.isArray(t.gate_planes) ||
          t.gate_planes.length !== t.space_gates || t.gate_planes.length > 512 ||
          !t.gate_planes.every(gatePlane))) ||
        !counter(t.total) || !counter(t.passed) || t.passed > t.total ||
        (t.total === 0 && (t.horizon === undefined || t.space_gates !== 0 || t.phase === 'track')) ||
        (t.rmse_m !== null && (!number(t.rmse_m) || t.rmse_m < 0)) ||
        !Array.isArray(t.guide_m) || t.guide_m.length < 2 || t.guide_m.length > 512 ||
        !t.guide_m.every(point => vector(point,3))) return null
    }
  }

  return sample as Snapshot
}

export function isNewSnapshot(current: Snapshot | null, candidate: Snapshot): boolean {
  return current === null || current.session_id !== candidate.session_id ||
    (candidate.sequence > current.sequence && candidate.tick >= current.tick &&
      candidate.sim_time_s >= current.sim_time_s)
}

export function streamStatus(connected: boolean, hasSnapshot: boolean, ageMs: number): StreamStatus {
  if (hasSnapshot && (!connected || ageMs >= STALE_AFTER_MS)) return 'stale'
  if (connected && hasSnapshot) return 'live'
  return connected ? 'connecting' : 'offline'
}

export function attitudeDegrees([x, y, z, w]: Vec4): Vec3 {
  const length = Math.hypot(x, y, z, w)
  x /= length
  y /= length
  z /= length
  w /= length
  const pitchSine = Math.min(1, Math.max(-1, 2 * (w * y - z * x)))
  const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  const roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
  const degrees = 180 / Math.PI
  return [roll * degrees, Math.asin(pitchSine) * degrees, yaw * degrees]
}
