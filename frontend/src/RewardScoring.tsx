import { t, tr } from './i18n.ts'
import { useEffect, useId, useState } from 'react'
import type { ReactNode } from 'react'
import { errorText, post } from './api.ts'
import type { RevisionRef } from './configuration.ts'
import type { RewardSummary, ScoringWeights } from './trainingScoring.ts'
import type { Precision, SuccessV2 } from './trainingTaskV2.ts'
import { BonusMode, PrecisionEditor } from './PrecisionScoring.tsx'
import { precisionKeys, hasScoringWeights, parsePositionErrorExample, rewardSummaryFrom, scoreValue, scoringFields, scoringKeys } from './trainingScoring.ts'

const defaultPositionErrorExample = '0.20'

const baseCostTerms = {
  position_weight: ['位置误差', '位置误差范数²'],
  linear_velocity_weight: ['线速度', '线速度范数²'],
  tilt_weight: ['机体倾角', '1 − cos(倾角)'],
  angular_velocity_weight: ['角速度', '角速度范数²'],
  action_magnitude_weight: ['动作幅度', '四路归一化动作的平方均值'],
  action_delta_weight: ['动作变化', '相邻归一化动作变化的平方均值'],
} as const

const formulaTitles: Record<string, string> = {
  base_step: '正常控制步的基础奖励',
  precision: '近目标精度代价',
  trajectory: '途中跟踪与终点判定',
  tracking_rewards: '途中奖励与扣分',
  tracking_mse: '位置与航向均方扣分',
  failure_step: '失败控制步的基础奖励',
  early_arrival: '早到分',
  sustained_hover: '持续悬停分',
}

export function RewardScoreSummary({ summary, showPositionErrorExample }: {
  summary: RewardSummary
  showPositionErrorExample?: boolean
}) {
  const { formulas, limits, weights, position_error_example: example } = summary
  return <div className="reward-score-summary">
    <p className="continuation-note">
      {tr(scoreValue(summary.max_episode_steps, '步'))} · {scoreValue(summary.control_hz, 'Hz')} · {tr(scoreValue(summary.nominal_duration_s, '秒仿真'))}
    </p>

    <dl className="run-facts reward-limits">
      <div><dt>{t("理论回报上界（未折扣）")}</dt><dd><strong>{tr(scoreValue(limits.episode_return_upper_bound, '分'))}</strong></dd></div>
      <div><dt>{t("每步基础奖励上限")}</dt><dd>{tr(scoreValue(limits.base_step_max, '分'))}</dd></div>
      <div><dt>{t("整回合基础回报上限")}</dt><dd>{tr(scoreValue(limits.base_episode_max, '分'))}</dd></div>
      {formulas.tracking_rewards && <>
        <div><dt>{t("其中 · 途中联合加分上限")}</dt><dd>{tr(scoreValue(limits.tracking_joint_max,'分'))}</dd></div>
        <div><dt>{t("其中 · 航点加分上限")}</dt><dd>{tr(scoreValue(limits.tracking_waypoint_max,'分'))}</dd></div>
      </>}
      <div><dt>{t("早到分上限")}</dt><dd>{tr(scoreValue(limits.early_arrival_max, '分'))}</dd></div>
      <div><dt>{t("持续悬停分上限")}</dt><dd>{tr(scoreValue(limits.sustained_hover_max, '分'))}</dd></div>
    </dl>
    {formulas.tracking_rewards && <><p className="continuation-note">{formulas.settlement}</p>
      <p className="continuation-note">{formulas.tracking_rewards}</p></>}
    {formulas.tracking_mse && <>
      <h4>{t("位置与航向均方扣分")}</h4>
      <p className="continuation-note">{formulas.tracking_mse}</p>
      <dl className="run-facts">
        <div><dt>{t("位置每步最多扣")}</dt><dd>{tr(scoreValue(limits.tracking_position_mse_cap,'分'))}</dd></div>
        <div><dt>{t("航向每步最多扣")}</dt><dd>{tr(scoreValue(limits.tracking_yaw_mse_cap,'分'))}</dd></div>
      </dl>
    </>}
    {showPositionErrorExample &&
      <p className="continuation-note">{t("位置误差为零时，位置代价也为零。位置权重改变有误差时的实得分，理论满分保持一致。")}</p>
    }

    {example && <>
      <h4>{t("位置误差扣分示例")}</h4>
      <p className="continuation-note">{t("固定位置误差下的单步示例。")}{tr(formulas.tracking_rewards && '按终点悬停计分，不含移动段与航点加分。')}{tr(formulas.precision && '位置代价包含平方代价与近目标精度代价。')}{t("其余代价及航向扣分均为零。")}</p>
      <dl className="run-facts mission-facts example-facts">
        <div><dt>{t("固定位置误差")}</dt><dd>{scoreValue(example.position_error_m, 'm')}</dd></div>
        <div><dt>{t("位置代价")}</dt><dd>{scoreValue(example.position_cost, '')}</dd></div>
        <div><dt>{t("每步基础分")}</dt><dd>{tr(scoreValue(example.base_step_reward, '分'))}</dd></div>
        <div><dt>{t("较单步满分少得")}</dt><dd>{tr(scoreValue(example.loss_from_full_score, '分'))}</dd></div>
      </dl>
    </>}
    <details className="training-advanced"><summary>{t("基础代价与航向扣分")}</summary>
    <dl className="run-facts reward-weight-list">
      {Object.entries(baseCostTerms).map(([key, [label, term]]) => <div key={key}>
        <dt>{tr(label)}{t("代价")}{tr(key === 'linear_velocity_weight' && weights.tracking_velocity_weight != null && '（准备与终点）')}</dt><dd>{t("权重")} {scoreValue(weights[key], '')} × ({term})</dd>
      </div>)}
      {weights.tracking_velocity_weight != null && <div><dt>{t("移动段速度代价")}</dt>
        <dd>{t("权重")} {scoreValue(weights.tracking_velocity_weight, '')} {t("×（实际速度与参考速度之差的范数²）")}</dd></div>}
      <div><dt>{t("航向扣分")}</dt><dd>{t("权重")} {scoreValue(weights.yaw_weight, '')} {t("× (1 − cos(航向误差))，每步最多扣")} {tr(scoreValue(limits.yaw_penalty_max_per_step, '分'))}</dd></div>
      <div><dt>{t("失败回报常量")}</dt><dd>{tr(scoreValue(weights.failure_reward, '分'))}</dd></div>
    </dl>
    {formulas.precision ? <>
      <p className="continuation-note">{formulas.base_step}{t("。失败步按原规则结算。")}</p>
      <h4>{t("早到分与悬停分结算")}</h4>
      <p className="continuation-note">{formulas.settlement}</p>
    </> : <p className="continuation-note">{t("各代价项下限为 0。先取加权代价之和的负指数，再扣除航向扣分，得到基础奖励。")}</p>}
    </details>
    <details className="training-advanced">
      <summary>{t("评分公式")}</summary>
      <p className="continuation-note">{limits.attainability}</p>
      <dl className="run-facts">
        {Object.entries(formulas).filter(([key]) => key in formulaTitles).map(([key, formula]) =>
          <div key={key}><dt>{formulaTitles[key]}</dt><dd>{formula}</dd></div>)}
        <div><dt>{t("奖励契约")}</dt><dd>{summary.version}</dd></div>
      </dl>
      {!formulas.precision && formulas.settlement && <p className="continuation-note">{formulas.settlement}</p>}
    </details>
  </div>
}

type DraftResult = { body: string; summary?: RewardSummary; error?: string }

export function RewardScoringFields({
  defaults, episodeSteps, holdSeconds, yawWeight, vehicle, scene, actionDeltaWeight,
  yawWeightField, showPositionErrorExample = false, success, precisionDefaults, tracking,
}: {
  defaults: ScoringWeights
  episodeSteps: number
  holdSeconds: number
  yawWeight: number
  vehicle?: RevisionRef | null
  scene?: RevisionRef | null
  actionDeltaWeight?: number
  success: SuccessV2
  tracking?: import('./trajectory.ts').Trajectory
  precisionDefaults?: Precision
  yawWeightField?: ReactNode
  showPositionErrorExample?: boolean
}) {
  const [weights, setWeights] = useState(defaults)
  const [precision, setPrecision] = useState(() =>
    tracking && precisionDefaults?.bonus_mode === 'segments'
      ? { ...precisionDefaults, bonus_mode: 'strict' as const } : precisionDefaults)
  const [positionLimit, setPositionLimit] = useState(success.position_m)
  const precisionPosition = precision ? positionLimit : undefined
  const exampleHintId = useId()
  const [positionError, setPositionError] = useState(() => parsePositionErrorExample(defaultPositionErrorExample))
  const [result, setResult] = useState<DraftResult | null>(null)
  const [revision, retry] = useState(0)
  const valid = (!precision || precisionKeys.every(k =>
    precision.cost_caps[k] >= 0 && precision.cost_caps[k] <= 1_000_000 &&
    precision.half_cost_multiples[k] > 0 && precision.half_cost_multiples[k] <= 1_000_000)) &&
    (precisionPosition === undefined || (Number.isFinite(precisionPosition) && precisionPosition > 0)) && Number.isInteger(episodeSteps) && episodeSteps >= 1 && episodeSteps <= 100000 &&
    Number.isFinite(holdSeconds) && holdSeconds > 0 && Number.isFinite(yawWeight) && yawWeight >= 0 && hasScoringWeights(weights)
  const draft = valid ? JSON.stringify({
    trajectory: tracking, max_episode_steps: episodeSteps, hold_s: holdSeconds, scoring: weights, yaw_weight: yawWeight, vehicle, scene,
    action_delta_weight: actionDeltaWeight, precision, precision_position_m: precisionPosition,
    ...(showPositionErrorExample && positionError !== null ? { example_position_error_m: positionError } : {}),
  }) : null

  useEffect(() => {
    if (draft === null) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const response = await post<unknown>('/api/training/goal-task/scoring', JSON.parse(draft), controller.signal)
        const summary = rewardSummaryFrom(response)
        if (summary === null) throw new Error('服务未返回有效的评分预览。')
        if (!controller.signal.aborted) setResult({ body: draft, summary })
      } catch (error) {
        if (!controller.signal.aborted) setResult({ body: draft, error: errorText(error) })
      }
    }, 120)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [draft, revision])

  const current = draft !== null && result?.body === draft ? result : null
  return <>
    {precision && <PrecisionEditor profile={precision} success={success} onPositionChange={setPositionLimit}
      update={setPrecision} atLimit={current?.summary?.precision_at_limit} />}
    <fieldset className="reward-scoring">
    <legend>{t("奖励与评分")}</legend>
    <div className="form-columns weight-fields">{yawWeightField}{scoringKeys.map((key) => <label key={key}>{scoringFields[key]}
      <input name={`scoring-${key}`} type="number" min={0} max={1000000} step="any" required defaultValue={defaults[key]}
        onChange={(event) => {
          const value = event.currentTarget.valueAsNumber
          setWeights((previous) => ({ ...previous, [key]: value }))
        }} />
    </label>)}</div>
    {tracking && <p className="continuation-note">{t("此处演示终点悬停计分。仅综合任务成功后发放加分，准备与移动阶段不累计悬停时间。")}</p>}
    {tracking && precisionDefaults?.bonus_mode === 'segments' && <input name="bonus_mode" type="hidden" value="strict" />}
    {precision && !tracking && <BonusMode profile={precision} update={setPrecision} />}
    {showPositionErrorExample && <label className="example-entry">{t("示例位置误差（m）")}
      <input type="text" inputMode="decimal" defaultValue={defaultPositionErrorExample} aria-describedby={exampleHintId}
        aria-invalid={positionError === null} onChange={(event) => setPositionError(parsePositionErrorExample(event.currentTarget.value))} />
      <span id={exampleHintId} className="field-note">
        {tr(positionError === null && '请输入非负有限数值。')}{t("此项仅用于预览。")}
      </span>
    </label>}
    <div aria-live="polite" aria-busy={valid && current === null}>
      {!valid ? <p className="form-feedback neutral">{t("请检查回合设置和奖励参数。精度代价上限应非负，灵敏度倍数必须大于 0。")}</p> : current?.summary
        ? <RewardScoreSummary summary={tr(current.summary)} showPositionErrorExample={showPositionErrorExample} /> : current?.error
          ? <p className="form-feedback error" role="alert">
            {tr(current.error)}<button type="button" className="run-link continuation-jump" onClick={() => {
              setResult(null)
              retry((previous) => previous + 1)
            }}>{t("重试")}</button>
          </p>
          : <p className="continuation-note">{t("正在更新评分上限…")}</p>}
    </div>
    </fieldset>
  </>
}
