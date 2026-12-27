import { t, tr } from './i18n.ts'
import { useState } from 'react'
import { TrajectoryFields } from './TrajectoryFields.tsx'
import { PositionRangeFields } from './GoalTaskFields.tsx'
import { SuccessInput } from './PrecisionScoring.tsx'
import { RewardScoringFields } from './RewardScoring.tsx'
import type { RevisionRef } from './configuration.ts'
import type { GoalTaskV2, UnifiedCurriculum } from './trainingTaskV2.ts'
import { courseStages, speedFields, speedKeys, successFields, successKeys, yawDegreesPerStage } from './trainingTaskV2.ts'

export function SuccessV2Fields({ defaults, controlHz, scoring, vehicle, scene }: {
  defaults: GoalTaskV2
  controlHz?: number
  scoring?: GoalTaskV2['scoring']
  vehicle?: RevisionRef | null
  scene?: RevisionRef | null
}) {
  const [limit, setLimit] = useState(defaults.max_episode_steps)
  const [hold, setHold] = useState(defaults.success.hold_s)
  const [yawWeight, setYawWeight] = useState(defaults.yaw_weight ?? NaN)
  const duration = controlHz && Number.isFinite(limit) && limit > 0 ? limit / controlHz : undefined
  const precision = scoring ? defaults.precision : undefined
  const yawWeightField = <label>{t("航向奖励权重")}
    <input name="yaw_weight" type="number" min={0} step="any" required defaultValue={defaults.yaw_weight ?? ''}
      onChange={(event) => setYawWeight(event.currentTarget.valueAsNumber)} />
  </label>
  const [route, setRoute] = useState(defaults.trajectory)
  return <>
    {route && <TrajectoryFields route={route} hz={controlHz} change={setRoute} />}
    <fieldset className="v2-success task-criteria">
    <legend>{tr(precision ? '成功判定与精度代价' : '回合成功判定')}</legend>
    <div className="criteria-timing">
      <label>{t("单回合最大步数")}
        <input name="max_episode_steps" type="number" min={1} max={100000} step={1} required
          defaultValue={defaults.max_episode_steps} onChange={event => setLimit(event.currentTarget.valueAsNumber)} />
      </label>
      <label>{tr(successFields.hold_s.label)}（{tr(successFields.hold_s.unit)}）
        <input name="success-hold_s" type="number" min={Number.MIN_VALUE} max={duration} step="any" required
          defaultValue={defaults.success.hold_s} onChange={event => setHold(event.currentTarget.valueAsNumber)} />
      </label>
      {controlHz && <output className="field-note" aria-live="polite">
        {duration?.toLocaleString('zh-CN') ?? '—'} {t("秒仿真 ·")} {controlHz} Hz
      </output>}
    </div>
    <p className="continuation-note">{tr(defaults.trajectory ? '以下五项仅判定终点悬停。途中还须满足航线与精度要求。' : '正常跑满回合，且末段五项指标连续满足达标阈值，才计为任务成功。')}</p>
    {!precision && <div className="form-columns">{successKeys.filter(key => key !== 'hold_s').map(key =>
      <label key={key}>{successFields[key].label}（{successFields[key].unit}）
        <SuccessInput field={key} defaults={defaults.success} />
      </label>)}</div>}
    {scoring ? <RewardScoringFields tracking={route} defaults={scoring} episodeSteps={limit} holdSeconds={hold}
      yawWeight={yawWeight} yawWeightField={yawWeightField} precisionDefaults={precision}
      success={defaults.success} vehicle={vehicle} scene={scene}
      actionDeltaWeight={defaults.position_task.reward?.action_delta_weight} showPositionErrorExample /> : yawWeightField}
  </fieldset>
  </>
}

export function UnifiedCurriculumFields({ defaults, precision, motion }: { motion?: boolean; defaults: UnifiedCurriculum; precision?: GoalTaskV2["precision"] }) {
  return <fieldset className="v2-success">
    <legend>{t("统一课程推进")}</legend>
    <p className="continuation-note">{tr(precision
      ? '每档重新累计完整窗口。严格任务成功率超过门槛后，下回合进入下一档。跨阶段同步切换位置和初速，评估不入窗。'
      : '每阶段完成整个统计窗口，且任务成功率严格高于门槛，才在下一回合同步扩大目标位置、航向和初始速度范围。')}</p>
    {precision && !motion && <p className="continuation-note">{courseStages.map(s => s+' ±'+precision.yaw_levels_deg[s].join('° → ±')+'°').join(' · ')}</p>}
    <div className="form-columns">
      <label>{t("统计窗口（回合）")}<input name="unified-window_episodes" type="number" min={1} max={10000} step={1}
        required defaultValue={defaults.window_episodes} /></label>
      <label>{t("推进成功率（0 ≤ 门槛 < 1）")}<input name="unified-success_threshold" type="number" min={0} max={1 - Number.EPSILON / 2} step="any"
        required defaultValue={defaults.success_threshold} /></label>
    </div>
  </fieldset>
}

export function GoalV2TaskFields({ defaults, scoringEnabled, vehicle, scene, controlHz, wizard }: {
  wizard?: boolean
  defaults: GoalTaskV2 & { curriculum: UnifiedCurriculum }
  scoringEnabled?: boolean
  controlHz?: number
  vehicle?: RevisionRef | null
  scene?: RevisionRef | null
}) {
  const precision = scoringEnabled ? defaults.precision : undefined
  return <>
    <div data-wizard-step={wizard ? 3 : undefined}><SuccessV2Fields defaults={defaults} controlHz={controlHz} scoring={scoringEnabled ? defaults.scoring : undefined}
      vehicle={vehicle} scene={scene} /></div>
    <div data-wizard-step={wizard ? 2 : undefined}>
    <UnifiedCurriculumFields motion={!!defaults.trajectory?.motion} defaults={defaults.curriculum} precision={precision} />
    <details className="training-advanced goal-options">
      <summary>{t("各阶段初始速度范围")}</summary>
      {courseStages.map((stage, index) => <fieldset key={stage}>
        <legend>{t("阶段")} {stage} {t("· 航向 ±")}{precision?.yaw_levels_deg[stage].slice(defaults.trajectory?.motion ? -1 : 0).join('° → ±') ?? yawDegreesPerStage[index]}°</legend>
        <div className="form-columns">{speedKeys.map((key) => <label key={key}>{speedFields[key]}（m/s）
          <input name={`speed-${index}-${key}`} type="number" min={0} step="any" required
            defaultValue={defaults.speed_curriculum.stages[index][key]} />
        </label>)}</div>
      </fieldset>)}
    </details>
    <PositionRangeFields stages={defaults.position_task.stages} unified />
    </div>
  </>
}
