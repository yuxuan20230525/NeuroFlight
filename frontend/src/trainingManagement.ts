import type { GoalTaskV2, UnifiedCurriculum } from './trainingTaskV2.ts'
import type { ScoringWeights } from './trainingScoring.ts'
import { precisionFieldKeys, precisionKeys, scoringKeys } from './trainingScoring.ts'

export const runRoot = '/api/training/runs'
export const managementRoot = '/api/training'

export type Grouping = { id: number; name: string }
export type RunMetadata = {
  display_name?: string | null
  category_id?: number | null
  category_name?: string | null
  group_id?: number | null
  group_name?: string | null
  deleted_at?: string | number | null
  child_count?: number
  run_dir?: string
  purge_pending?: boolean
  purge_error?: string | null
  latest_return?: number | null
  task_success_rate?: number | null
  position_success_rate?: number | null
  yaw_success_rate?: number | null
}

export type ForkOrigin = {
  changes?: { reference_initialization?: string }
  source_run_id: string
  source_checkpoint_id: string
  weight_initialization: 'weights' | 'fresh'
  inherit_curriculum_stage?: boolean
  ready?: boolean
  source_model_sha256?: string
}

export type ForkRequest = {
  hook_id?: string
  checkpoint_id: string
  steps: number
  seed: number | null
  weight_initialization?: 'weights' | 'fresh'
  inherit_curriculum_stage: boolean
  changes: Record<string, unknown>
  metadata: Pick<RunMetadata, 'display_name' | 'category_id' | 'group_id'>
}

export type RunFilters = {
  scope: 'all' | 'running' | 'paused' | 'completed' | 'interrupted' | 'trash'
  search: string
  algo: '' | 'ppo' | 'sac'
  category: string
  group: string
  sort: 'created_at' | 'step'
}

export const initialFilters: RunFilters = { scope: 'all', search: '', algo: '', category: '', group: '', sort: 'created_at' }

export function runsQuery(filters: RunFilters): string {
  const query = new URLSearchParams()
  if (filters.scope === 'trash') query.set('trash', 'true')
  else if (filters.scope !== 'all') query.set('status', filters.scope)
  if (filters.search.trim()) query.set('q', filters.search.trim())
  if (filters.algo) query.set('algo', filters.algo)
  if (filters.category) query.set('category_id', filters.category)
  if (filters.group) query.set('group_id', filters.group)
  if (filters.sort !== 'created_at') query.set('sort', filters.sort)
  return query.size ? `${runRoot}?${query}` : runRoot
}

export function checkpointId(path: string): string {
  return path.split('/').at(-1) ?? ''
}

export function parseForkOverrides(text: string): Record<string, unknown> {
  if (!text.trim()) return {}
  let value: unknown
  try { value = JSON.parse(text) } catch { throw new Error('无法解析配置 JSON。') }
  if (!value || Array.isArray(value) || typeof value !== 'object') throw new Error('配置调整必须是 JSON 对象。')
  return value as Record<string, unknown>
}

export function forkTaskChanges(
  base: GoalTaskV2 | null, selected: GoalTaskV2 | null, defaultCourse?: UnifiedCurriculum, defaultScoring?: ScoringWeights,
): Record<string, unknown> {
  if (!selected) return {}
  if (!base) return { goal_task_v2: selected }
  const updates: Omit<Partial<GoalTaskV2>, 'curriculum'> & { curriculum?: Partial<UnifiedCurriculum> } = {}
  if (selected.trajectory && JSON.stringify(selected.trajectory) !== JSON.stringify(base.trajectory)) {
    updates.trajectory = selected.trajectory
  }
  if (selected.yaw_weight !== base.yaw_weight) updates.yaw_weight = selected.yaw_weight
  if (selected.max_episode_steps !== base.max_episode_steps) updates.max_episode_steps = selected.max_episode_steps
  if (Object.entries(selected.success).some(([key, value]) => value !== base.success[key as keyof GoalTaskV2['success']])) {
    updates.success = selected.success
  }
  const course = base.curriculum ?? defaultCourse
  if (selected.curriculum) {
    const courseChanges = Object.entries(selected.curriculum).filter(([key, value]) => value !== course?.[key as keyof UnifiedCurriculum])
    if (courseChanges.length) updates.curriculum = Object.fromEntries(courseChanges)
  }
  if (selected.precision && base.precision) {
    const edits: Record<string, unknown> = {}
    for (const field of precisionFieldKeys) {
      const changed = precisionKeys.filter(key => selected.precision![field][key] !== base.precision![field][key])
      if (changed.length) edits[field] = Object.fromEntries(changed.map(k => [k, selected.precision![field][k]]))
    }
    if (selected.precision.bonus_mode !== base.precision.bonus_mode) edits.bonus_mode = selected.precision.bonus_mode
    if (Object.keys(edits).length) Object.assign(updates, { precision: edits })
  }
  const scores = selected.scoring
  const initialScores = base.scoring ?? defaultScoring
  if (scores && scoringKeys.some((key) => scores[key] !== initialScores?.[key])) {
    updates.scoring = scores
  }
  return Object.keys(updates).length ? { goal_task_v2: updates } : {}
}
