import type { CourseStage, SuccessV2 } from './trainingTaskV2.ts'
import type { Vec3 } from './telemetry.ts'

export type RotorConfig = {
  name: string
  position_m: Vec3
  spin: 'cw' | 'ccw'
  thrust_coefficient: number
  yaw_moment_per_thrust: number
  max_speed_rad_s: number
  time_constant_up_s: number
  time_constant_down_s: number
}

type ConfigBase = { schema_version: 1; name: string; source: string; units: 'SI' }

export type VehicleConfig = ConfigBase & {
  type: 'vehicle'
  body_frame: 'FLU'
  mass_kg: number
  center_of_mass_m: Vec3
  inertia_kg_m2: [Vec3, Vec3, Vec3]
  collision_template: 'x500' | 'generic'
  rotors: [RotorConfig, RotorConfig, RotorConfig, RotorConfig]
}

export type SceneConfig = ConfigBase & {
  type: 'scene'
  world_frame: 'Z-up'
  initial_position_m: Vec3
  initial_rpy_rad: Vec3
  gravity_m_s2: number
  ground: 'plane'
  motion: 'hover' | 'demo'
}

export type Config = VehicleConfig | SceneConfig
export type ConfigKind = Config['type']
export type RevisionRef = { id: string; revision: number }
export type ConfigRevision = RevisionRef & { sha256: string; name: string }
export type SavedConfig<T extends Config = Config> = RevisionRef & { sha256: string; config: T }
export type Catalog<T extends Config = Config> = { default: T; builtins: Record<string, T>; revisions: ConfigRevision[] }

export type ReviewedModel = {
  run_id: string
  step: number
  checkpoint: string
  config_sha256: string
  model_sha256: string
  max_episode_steps: number
  success: SuccessV2
  episodes: number
  successes: Record<CourseStage, number>
}

export type PreviewSession = {
  source: 'best' | 'trim' | 'trajectory'
  finished: boolean
  fixed_seed: number | null
  last_policy?: PreviewSession['policy']
  notice?: string | null
  policy: (ReviewedModel & { stage: CourseStage; baseline?: boolean
    selection: 'best' | 'latest'; fixed_seed: number | null; preset: string | null
    trajectory?: import('./trajectory.ts').Trajectory; evaluation_task_sha256?: string
    observation_dimensions?: number; reference_lookahead_s?: number; yaw_lookahead_s?: number
    reference_transfer?: { source_run: string; checkpoint_id: string; source_step: number; source_model_sha256: string }
  }) | null
  revision: string
  status: 'running' | 'paused' | 'stopped' | 'failed'
  session_id: string | null
  profile: string | null
  vehicle: VehicleConfig | null
  scene: SceneConfig | null
  message: string | null
}

export const revisionOption = ({ id, revision }: RevisionRef) => JSON.stringify([id, revision])
