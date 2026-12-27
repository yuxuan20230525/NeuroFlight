import { t } from './i18n.ts'
import type { PreviewSession } from './configuration.ts'
import type { CourseStage } from './trainingTaskV2.ts'
import type { RouteDefaults } from './trajectory.ts'

type Checkpoint = { checkpoint: string; step: number; model_sha256: string }
export type Preset = { id: string; label: string; description: string }
export type PreviewModel = {
  number: number; task_version?: string | null; run_id: string; created_at: number; display_name: string
  kind: 'trajectory' | 'hover'; dimensions: number; unified: boolean; motion: boolean
  presets: Record<CourseStage, Preset[]>
  latest: Checkpoint | null
  best: (Checkpoint & { screening_passed: boolean; stages: Record<CourseStage, { successes: number; episodes: number }> }) | null
}
export type PreviewOptions = {
  source: PreviewSession['source']
  stage?: CourseStage
  run_id?: string
  selection?: 'best' | 'latest'
  route?: Omit<RouteDefaults, 'shapes'>
  preset?: string
  seed?: number
  reuse_model?: boolean
}
export type LivePolicy = NonNullable<PreviewSession['policy']>

export function modelNumber(model: PreviewModel) {
  return '#' + String(model.number).padStart(3, '0')
}

const created = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit',
  hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
})

export function modelLabel(model: PreviewModel) {
  return [modelNumber(model), created.format(model.created_at * 1000),
    [model.task_version, model.dimensions + ' ' + t('维'), model.kind === 'hover' ? t('最佳悬停模型') : model.display_name].filter(Boolean).join(' · ')].join('　')
}

export function modelOptions(model: PreviewModel, stage: CourseStage, previous?: LivePolicy | null): PreviewOptions {
  const baseline = model.kind === 'hover'
  const preset = model.presets[stage].find(p => p.id === previous?.preset)?.id
  return {
    source: baseline ? 'best' : 'trajectory', run_id: baseline ? undefined : model.run_id,
    stage, preset, selection: model.best ? 'best' : 'latest', seed: previous?.fixed_seed ?? undefined,
  }
}

export function activeOptions(policy: LivePolicy): PreviewOptions {
  const track = policy.trajectory
  return {
    source: track ? 'trajectory' : 'best',
    stage: policy.stage, selection: policy.selection,
    run_id: track && !policy.baseline ? policy.run_id : undefined,
    route: track && track.version !== 'unified-actor-v1'
      ? { trajectory: track, max_episode_steps: policy.max_episode_steps } : undefined,
    seed: policy.fixed_seed ?? undefined, preset: policy.preset ?? undefined, reuse_model: true,
  }
}

export function testSeed(input: string, current?: number) {
  const seed = input.trim() === '' ? current : Number(input)
  if (seed === undefined || !Number.isInteger(seed) || seed < 0 || seed > 4294967295)
    throw new Error('请填写 0 至 4294967295 的整数种子，或等待当前回合加载。')
  return seed
}
